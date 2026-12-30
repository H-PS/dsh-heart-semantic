"""Measure actual offline PAS requests. No model, provider, downloads or private data."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import resource
from time import perf_counter_ns, process_time_ns

from s90_lanes.affect import LivingSession, PasSession
from s90_integrated.schema import utf16_length


IDENTITIES = dict(scope="pas91", agent="assistant", self_speaker="speaker", zone="UTC")
ARMS = {"legacy": None, "pool": 512, "full": 512, "pool128": 128, "tight": 128, "small": 64}
KINDS = ("memory", "association", "life", "mood", "relationship", "personality")
TRAIN = ("雨刚停，窗外就亮了起来。", "今天走了很久，回家打算休息一下。", "出门以后发现忘带伞了。",
         "路上遇到了好久没见的老朋友。", "一想到明天要早起就睡不着了。", "看完书，一起去楼下散散步吧。")


def serialize(text, context):
    return json.dumps({"context": context, "messages": [{"role": "user", "content": text}]},
                      ensure_ascii=False, separators=(",", ":"))


def train_counter():
    import tokenizers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if tokenizers.__version__ != "0.21.4":
        raise RuntimeError("use tokenizers==0.21.4 for the reference measurement")
    encoder = Tokenizer(models.BPE())
    encoder.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    encoder.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=512, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    examples = [serialize(text, [{kind: other}]) for kind, text in zip(KINDS, TRAIN, strict=True)
                for other in TRAIN if text != other]
    encoder.train_from_iterator(examples, trainer=trainer)
    for text in (*TRAIN, '🌕\n"大写Ａ"   '):
        if encoder.decode(encoder.encode(text).ids) != text:
            raise ValueError("byte-level round trip failed")
    model = encoder.to_str().encode()
    metadata = dict(package="tokenizers", version=tokenizers.__version__, algorithm="byte-level BPE",
                    training_examples=len(examples), vocab=encoder.get_vocab_size(), bytes=len(model),
                    sha256=sha256(model).hexdigest())
    return lambda text: len(encoder.encode(text).ids), metadata


def cases():
    for topic, last in (("咖啡", "喝"), ("奶茶", "喝"), ("果汁", "喝"), ("蛋糕", "吃"),
                        ("面包", "吃"), ("苹果", "吃"), ("杂志", "看"), ("小说", "看")):
        yield topic, "theme", [f"我{verb}了{topic}。" for verb in "买订送拿放取" + last], False
    for tool, verb, old, new in (("相机", "拍", "照片", "风景"), ("手机", "拍", "天空", "晚霞"),
                                 ("铅笔", "画", "小狗", "小猫"), ("毛笔", "写", "春联", "书法")):
        yield tool, "instrument", [f"我买了{tool}。", f"我用{tool}{verb}了{old}。", f"我{verb}了{new}。",
                                  f"我看了{new}。", f"我用{tool}{verb}了{new}。"], True
    yield "denied", "control", ["我买了樱桃。", "我吃了樱桃。"], False
    yield "permitted", "control", ["我买了樱桃。", "我吃了樱桃。"], False
    yield "duplicate", "control", ["我买了西瓜。", "我买了西瓜。", "我吃了西瓜。"], False
    yield "retracted", "control", ["我买了橘子。", "刚才那句我讲错了。", "我吃了橘子。"], False
    yield "retained", "control", ["我买了橘子。", "刚才那句我没讲错。", "我吃了橘子。"], False
    yield "unicode", "control", ['  🌙他说：“先别动。”\n'], False


def receipts():
    shared = dict(scope="pas91", agent="assistant", audience="speaker", version=1, at_utc=3600, allow_context=True)
    pair = dict(shared, id="walk", phase="completed", origin="life.experienced", impact=0.7,
                life="沿着河边走了一圈。", mood="🍂心情舒展多了。")
    profiles = [dict(shared, id=kind, origin=origin, text=text, evidence_id=kind + "-receipt",
                     evidence_version=2, expires_utc=6000) for kind, origin, text in (
                         ("relationship", "relationship.confirmed", "周末常一起聊摄影。"),
                         ("personality", "personality.published", "说话一向简短、温和。"))]
    return [pair], profiles


def legacy_request(view):
    pas = view["pas"]
    context = [{"memory": item["text"]} for item in pas["context"]]
    if pas["living"]:
        context.append({kind: pas["living"][kind] for kind in ("life", "mood")})
    return serialize(pas["current"]["text"], context)


def inspect(view, messages, payload, count):
    pas = view["pas"]
    text = messages[-1]["text"]
    request = json.loads(payload)
    if not (view["healthy"] and view["authorized"] and text == pas["current"]["text"]
            and request["messages"] == [dict(role="user", content=text)]):
        raise ValueError("unavailable or changed message")
    pair = pas["living"]
    expected = []
    for item, link in zip(pas["context"], view["association"], strict=True):
        turn = item["turn"]
        source = {key: messages[turn][key] for key in ("id", "speaker", "version")}
        if not (turn == link["earlier"][0] and item["text"] == messages[turn]["text"]
                and source == view["sources"][turn] and messages[turn]["allow_context"]):
            raise ValueError("unbound history")
        kind = "association" if link["basis"] in ("same_method", "reply_instrument") else "memory"
        if "packet" in pas and (item["source"] != source or item["kind"] != kind):
            raise ValueError("source sidecar mismatch")
        expected.append({kind: item["text"]})
    if pair:
        activity = receipts()[0][0]
        if (pair["source"] != {key: activity[key] for key in ("origin", "scope", "agent", "audience",
                                                             "id", "version", "at_utc")}
                or any(pair[key] != activity[key] for key in ("life", "mood"))):
            raise ValueError("unbound Life or mood")
        expected.append({key: pair[key] for key in ("life", "mood")})
    if any(row != {r["id"]: r for r in receipts()[1]}.get(key) for key, row in pas.get("profiles", {}).items()):
        raise ValueError("unbound profile")
    expected.extend({key: row["text"]} for key, row in pas.get("profiles", {}).items())
    groups = request["context"]
    texts = [value for group in groups for value in group.values()]
    if (sorted(groups, key=str) != sorted(expected, key=str) or len(set(texts + [text])) != len(texts) + 1
            or sum(map(utf16_length, texts)) != pas["used_utf16"] or pas["used_utf16"] > pas["budget_utf16"]
            or serialize(text, groups) != payload):
        raise ValueError("material mismatch")
    tokens = count(payload)
    packet = pas.get("packet")
    if packet and not (tokens == packet["tokens"] <= packet["budget_tokens"] and packet["status"] == "packed"
                       and packet["material_count"] == len(texts) and packet["generation_calls"] == 0
                       and packet["current_tokens"] == count(serialize(text, []))):
        raise ValueError("request accounting mismatch")
    return dict(kinds=dict(Counter(key for group in groups for key in group)), materials=len(texts),
                tokens=tokens, history=len(pas["context"]), utf16=pas["used_utf16"],
                current_tokens=count(serialize(text, [])), turns=[item["turn"] for item in pas["context"]],
                counter_calls=packet["counter_calls"] if packet else 1, sha256=sha256(payload.encode()).hexdigest())


def frontier(payload, count, budget):
    """Exact diagnostic over ordered subsets of a wide packet, never a serving algorithm.

    Hold the top history anchor (when present) and the complete Life pair fixed.
    Only compare history and profile counts. Score every serialized trial because
    the whole-request counter need not be additive or even monotone.
    """
    request = json.loads(payload)
    text = request["messages"][0]["content"]
    groups = request["context"]
    if len(groups) > 11:
        raise ValueError("unexpected candidate count")
    best = {}
    trials = 0
    history = [i for i, g in enumerate(groups) if "memory" in g or "association" in g]
    required = set(history[:1]) | {i for i, g in enumerate(groups) if "life" in g}
    optional = sorted(set(range(len(groups))) - required)
    for k in range(len(optional) + 1):
        for extra in combinations(optional, k):
            chosen = required.union(extra)
            subset = [groups[i] for i in sorted(chosen)]
            price = count(serialize(text, subset))
            trials += 1
            if price <= budget:
                profiles = sum("relationship" in g or "personality" in g for g in subset)
                best[profiles] = max(best.get(profiles, 0), len(chosen.intersection(history)))
    return dict(trials=trials, max_history={str(k): v for k, v in best.items()})


def run_case(case, arm, count):
    name, family, texts, reply = case
    calls = 0

    def measured(payload):
        nonlocal calls
        calls += 1
        return count(payload)

    session = (LivingSession(**IDENTITIES, modal_policy="clausal", ancestor_policy="provenance")
               if arm == "legacy" else PasSession(**IDENTITIES, tokenizer="pas91-bpe", count_tokens=measured,
                                                 budget_tokens=ARMS[arm]))
    activities, profiles = receipts()
    messages, latencies = [], []
    for position, text in enumerate(texts):
        last = position + 1 == len(texts)
        row = dict(scope="pas91", speaker="speaker", id=str(position), version=1, text=text,
                   allow_context=name != "denied" or last)
        if reply and last:
            row["reply_to"] = ["0", 1]
        messages.append(row)
        kwargs = dict(activities=activities if last else [], now_utc=5400)
        if arm != "legacy":
            kwargs["profiles"] = profiles if last and arm not in ("pool", "pool128") else []
        before = calls
        started, cpu = perf_counter_ns(), process_time_ns()
        view = session.begin(messages, **kwargs)
        if arm == "legacy":
            payload = legacy_request(view)
            measured(payload)
        else:
            payload = view["pas"]["packet"]["request_json"]
        latencies.append(((perf_counter_ns() - started) / 1e6, (process_time_ns() - cpu) / 1e6))
        result = inspect(view, messages, payload, count)
        if result["counter_calls"] != calls - before:
            raise ValueError("trial count drift")
    if name in ("denied", "retracted", "unicode") and result["history"]:
        raise ValueError("forbidden or nonexistent material")
    if name in ("permitted", "retained", "duplicate") and result["history"] != 1:
        raise ValueError("lost allowed control or duplicate history")
    if name in ("permitted", "retained") and result["turns"] != [0]:
        raise ValueError("wrong permitted source")
    if arm == "full":
        result["frontier128"] = frontier(payload, count, 128)
    result["all_turn_calls"] = calls
    if session.begin(messages, **kwargs) is not None or calls != result["all_turn_calls"]:
        raise ValueError("redelivery published a second preview")
    return dict(result, family=family), latencies


def summarize(rows):
    keys = ("materials", "tokens", "current_tokens", "history", "counter_calls", "all_turn_calls")
    return dict(cases=len(rows), **{key: sum(row[key] for row in rows) for key in keys},
                kinds={kind: sum(row["kinds"].get(kind, 0) for row in rows) for kind in KINDS},
                all_six=sum(set(row["kinds"]) == set(KINDS) for row in rows),
                above_128=sum(row["tokens"] > 128 for row in rows), max_tokens=max(row["tokens"] for row in rows))


def benchmark():
    start = perf_counter_ns()
    count, tokenizer = train_counter()
    training_ms = (perf_counter_ns() - start) / 1e6
    rows = {arm: {} for arm in ARMS}
    elapsed = {arm: [] for arm in ARMS}
    start = perf_counter_ns()
    run_case(("warmup", "warmup", ["我打开了窗户。"], False), "full", count)
    warmup_ms = (perf_counter_ns() - start) / 1e6
    for index, case in enumerate(cases()):
        order = list(ARMS)
        offset = index % len(order)
        for arm in order[offset:] + order[:offset]:
            row, timings = run_case(case, arm, count)
            rows[arm][case[0]] = row
            elapsed[arm].extend(timings)
    performance = {}
    for arm, times in elapsed.items():
        metrics = dict(turns=len(times), turns_per_second=1000 * len(times) / sum(t[0] for t in times))
        for index, clock in enumerate(("wall", "cpu")):
            values = sorted(t[index] for t in times)
            metrics[clock] = {f"p{p}_ms": values[ceil(p * len(times) / 100) - 1] for p in (50, 95, 99)}
        performance[arm] = metrics
    for name, wide in rows["full"].items():
        for arm in ("pool128", "tight"):
            row = rows[arm][name]
            profiles = sum(row["kinds"].get(kind, 0) for kind in ("relationship", "personality"))
            if (row["turns"][:1] != wide["turns"][:1] or not row["kinds"].get("life")
                    or not set(row["turns"]) <= set(wide["turns"])):
                raise ValueError("incomparable anchor, candidate supply or Life constraint")
            limit = wide["frontier128"]["max_history"][str(profiles)]
            if row["history"] > limit:
                raise ValueError("history exceeds subset bound")
            row["history_slack"] = limit - row["history"]
    families = sorted({row["family"] for row in rows["full"].values()})
    return dict(tokenizer=tokenizer, budgets=ARMS, generation_calls=0, provider_cost=None, rows=rows,
                totals={arm: summarize(items.values()) for arm, items in rows.items()},
                without_family={family: {arm: summarize([row for row in items.values() if row["family"] != family])
                                         for arm, items in rows.items()} for family in families},
                timings=performance, training_ms=training_ms, warmup_ms=warmup_ms,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark()
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report["tokenizer"], report["rss_kib"])
    for name, totals in report["totals"].items():
        print(name, totals, report["timings"][name])
