"""Synthetic host attestations for the local FeedbackSession. No real receipts."""
from hashlib import sha256

from scripts.replay_self96 import BINDING, chain, event

SCOPE = {k: BINDING[k] for k in ("agent", "audience", "scope")}
SCOPE["stream"] = "feedback102"
SESSION = dict(SCOPE, effect_binding=BINDING)
REPLY = "🎈我买了小花。\n我买了小花。"


def record(seq, action, **fields):
    return dict(dict(SCOPE, seq=seq, action=action, at_utc=seq), **fields)


def message(seq, name="a", speaker="assistant", text=REPLY, **fields):
    data = dict(id=name, version=1, speaker=speaker, text=text, allow_context=True,
                expires_utc=500, world="conversation")
    return record(seq, "message", **dict(data, **fields))


def withdrawal(seq, msg):
    return record(seq, "withdraw", id=msg["id"], version=msg["version"]+1, speaker=msg["speaker"])


def delivery(msg, **proof):
    seq = msg["seq"]
    stages = ("generated", "submitted", "delivered", "displayed")
    return [record(seq+i, stage, id=msg["id"], target=seq, version=msg["version"],
                   previous=seq+i-1 if i > 1 else 0, evidence="delivery-" + str(seq+i),
                   digest=sha256(msg["text"].encode()).hexdigest(), **(proof if i == 1 else {}))
            for i, stage in enumerate(stages, 1)]


def effect(seq, inner):
    data = inner.copy()
    data["self_seq"] = data.pop("seq")
    return dict(data, seq=seq, action="effect", self_stream=data["stream"], stream=SCOPE["stream"])


def comment(seq, target=1, **fields):
    return message(seq, **dict(dict(name=f"user-{seq}", speaker="owner",
                                    text="应为小草。也有绿叶。", reply=target), **fields))


def claim(seq, target=1, **fields):
    data = dict(source=seq-1, target=target, display=target+4, start=12, end=14, quote="小花",
                source_start=2, source_end=4, source_quote="小草", assessment="correct",
                expires_utc=450, about="wording")
    return record(seq, "feedback", **dict(data, **fields))


def dialogue(with_effect=False):
    rows = []
    proof = {}
    if with_effect:
        rows = [effect(i, item) for i, item in enumerate(chain(), 1)]
        proof = dict(operation="first", attempt=3, target_version=1, provider_version=1,
                     proof=5, proof_evidence="effect1")
    index = len(rows) + 1
    target = message(index)
    return [*rows, target, *delivery(target, **proof), comment(index+5, index),
            claim(index+6, index, about="effect" if with_effect else "wording")]


def cases():
    """One focus decision per case. Only the declared final claim is scored."""
    base = dialogue()
    verified = dialogue(True)
    yield "wording", base, 7, "bind"
    yield "effect", verified, 12, "bind"
    yield "undo", base+[record(8, "undo", actor="owner", claim=7)], 7, "empty"
    yield "ambiguous", base[:6]+[record(7,"ambiguous",source=6)], 7, "empty"

    def change(rows, index, **fields):
        return [dict(r, **fields) if i == index else r for i,r in enumerate(rows,1)]

    for assessment in ("approve","reject"):
        yield assessment, change(base,7,assessment=assessment), 7, "bind"
    yield "first_identical_occurrence", change(base,7,start=5,end=7), 7, "bind"
    yield "unrelated_control", base+[message(8,"x"),withdrawal(9,message(8,"x"))], 7, "bind"
    yield "revised_source", base+[comment(8,name="user-6",version=2),claim(9)], 9, "bind"
    revised = message(8,version=2)
    new = base + [revised, *delivery(revised),comment(13,8),claim(14,8)]
    yield "new_revision", new, 14, "bind"
    yield "revised_target", new, 7, "empty"
    yield "wrong_display", change(new,14,display=5), 14, "reject"
    yield "no_explicit_reply", base[:5]+[message(6,"f","owner","应为小草。"),claim(7)], 7, "reject"
    for label, index in (("target",1),("source",6)):
        yield label+"_withdrawn", base+[withdrawal(8,base[index-1])], 7, "empty"
        for reason, attrs in (("denied",dict(allow_context=False)),("fiction",dict(world="fiction")),
                              ("expired",dict(expires_utc=30))):
            yield label+"_"+reason, change(base,index,**attrs), 7, "empty"
    yield "expired_correction", change(base,7,expires_utc=30), 7, "empty"
    for stage in ("failed","unknown"):
        yield stage, change(base,5,action=stage), 7, "reject"
    for i in range(2,6):
        yield f"invalidated_{i}", base+[record(8,"invalidate",receipt=i,evidence="bad")], 7, "empty"
    for k,v in dict(quote="花",source_quote="花",start=1,end=30).items():
        yield "changed_"+k, change(base,7,**{k:v}), 7, "reject"
    yield "competing", base+[comment(8),claim(9)], 7, "empty"
    yield "denied_competitor", base+[comment(8,allow_context=False),claim(9)], 7, "bind"
    yield "unlinked_effect", change(base,7,about="effect"), 7, "empty"
    for i in range(1,6):
        removed = effect(13,event(6,"withdraw",source=i,at_utc=13))
        yield f"retired_effect_{i}", verified+[removed], 12, "empty"
    for state in ("failed","unknown","partial"):
        yield "proof_"+state, change(verified,5,outcome=state), 12, "empty"
    for key, value in dict(operation="second",attempt=2,proof=4,provider_version=2,
                           proof_evidence="return1",target_version=2).items():
        yield "mismatched_"+key, change(verified,7,**{key:value}), 12, "empty"


def shortcuts(rows, seq):
    """Raw association opportunities only. No calls or feedback objects are produced."""
    from s90_integrated.schema import ContractError
    from s90_lanes.feedback import _excerpt
    decision = rows[seq-1]
    source = rows[decision["source"]-1]
    has_reply = "reply" in source
    if not has_reply or decision["action"] != "feedback" or decision["target"] != source["reply"]:
        return has_reply, False
    try:
        _excerpt(decision, rows[source["reply"]-1])
        _excerpt(decision, source, "source_")
    except ContractError:
        return True, False
    return True, True


def replay(rows, seq, *, drop_effect=False):
    from s90_integrated.schema import ContractError
    from s90_lanes.feedback import FeedbackSession
    if drop_effect:
        # Isolation only. Return a Boolean, never promote this to an effect receipt.
        rows = [dict(r,about="wording") if r.get("about") == "effect" else r for r in rows]
    try:
        result = FeedbackSession(**SESSION).project(rows, through=len(rows), now_utc=30)
    except ContractError:
        return "reject"
    return "bind" if any(t["claim"] == seq for t in result["feedback"]) else "empty"


def audit(smoke=False):
    import json
    from collections import Counter
    from s90_lanes.feedback import FeedbackSession
    offered = list(cases())
    if smoke:
        offered = offered[:4]
    arms = ("reply_reference", "plus_two_quotes", "without_effect_check", "session")
    counts = {k: Counter(tp=0,fp=0,tn=0,fn=0) for k in arms}
    traces = {}
    prefixes = 0
    encode = lambda data: json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    fingerprint = sha256(encode(offered)).hexdigest()
    for name, rows, seq, expected in offered:
        actual = replay(rows,seq)
        if name in traces or actual != expected:
            raise ValueError((name,actual,expected))
        tests = (*shortcuts(rows,seq), replay(rows,seq,drop_effect=True)=="bind", actual=="bind")
        for key,found in zip(arms,tests,strict=True):
            counts[key][("t" if found == (expected=="bind") else "f")+("p" if found else "n")] += 1
        traces[name] = dict(target_claim=seq, expected=expected, observed=actual,
                            predicts=dict(zip(arms,tests,strict=True)))
        if expected == "reject":
            continue
        session = FeedbackSession(**SESSION)
        for i in range(len(rows)+1):
            params = dict(through=i,now_utc=rows[i-1]["at_utc"] if i else 0)
            part = rows[:i]
            v = session.project(part,**params)
            if v != session.project(part,**params) or v != FeedbackSession(**SESSION).project(part,**params):
                raise ValueError(("replay mismatch",name,i))
            prefixes += 1
        again = session.project(rows,through=len(rows),now_utc=30)
        if any(c["claim"]==seq for c in again["feedback"]) != (expected=="bind"):
            raise ValueError(("final mismatch", name))
    if sha256(encode(offered)).hexdigest() != fingerprint:
        raise ValueError("input mutated")
    return dict(schema="s90.feedback102.v1",host="NOT_RUN",input_kind="synthetic_attestations",
                input_sha256=fingerprint, external_calls=0, prefix_checks=prefixes, cases=len(traces),
                counts=counts, traces=traces)


def performance():
    import resource
    from math import ceil
    from time import perf_counter_ns, process_time_ns
    t0 = perf_counter_ns()
    from s90_lanes.feedback import FeedbackSession
    data = dialogue(True)
    first = FeedbackSession(**SESSION).project(data,through=len(data),now_utc=len(data))
    cold = perf_counter_ns()-t0
    if len(first["feedback"]) != 1:
        raise ValueError("cold read failed")
    costs = {}
    for size in (12,64,256):
        rows = data+[message(i,f"unused-{i}") for i in range(13,size+1)]
        session = FeedbackSession(**SESSION)
        opts = dict(through=size,now_utc=size)
        if len(session.project(rows,**opts)["feedback"]) != 1:
            raise ValueError("warmup failed")
        samples = []
        start = perf_counter_ns()
        for _ in range(100):
            t = process_time_ns()
            v = session.project(rows,**opts)
            samples.append((process_time_ns()-t)/1e6)
            if len(v["feedback"]) != 1 or v["through"] != size:
                raise ValueError("missing claim")
        elapsed = perf_counter_ns()-start
        costs[str(size)] = dict(reads=len(samples),cpu_ms_p50_p95_p99=[
            round(sorted(samples)[ceil(p*len(samples))-1],4) for p in (.5,.95,.99)],
            reads_per_wall_second=round(1e9*len(samples)/elapsed,2))
    return dict(first_module_import_and_read_ms=round(cold/1e6,4), loads=costs,
                peak_rss_linux_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--performance", action="store_true")
    flags = parser.parse_args()
    print(json.dumps(performance() if flags.performance else audit(flags.smoke),indent=2,sort_keys=True))
