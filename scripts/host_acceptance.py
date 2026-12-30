"""Prepare S90 offline worksheets and rehearse the read-only adapter without a host."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys


ROUTES = {
    "QQ-DSH": (
        "DSH", "隔离 QQ 会话经适配器送官方 DSH，再核原渠道回执",
        "仅 DSH 处理一次，回到原会话，独立处理器无调用",
        "跨 DSH 压缩阈值，重启插件后定位原句并撤销摘要",
        "宿主原生压缩只有一份，插件不二压，工具批次和原文可恢复",
    ),
    "QQ-native": (
        "NATIVE", "隔离 QQ 会话切到独立处理器，核路由和原渠道回执",
        "只走自管链，DSH 无调用，回到原会话且仅一次",
        "独立 CMS 跨阈值压缩，重启自管进程后恢复并撤销",
        "只有自管宿主持久化，工具批次与原话可恢复，DSH 无副本",
    ),
    "Private API": (
        "API", "隔离客户端提交带会话范围的请求，同时观察两个 QQ 出口",
        "响应只回原调用方，另会话不可读，不借用 QQ 身份或发送",
        "同一调用方跨压缩阈值后恢复并撤销，换调用方再查",
        "按声明的会话归属仅压一次，工具批次与原话可恢复且不跨调用方",
    ),
}


def cases(route):
    prefix, ingress, reply, compress, restore = ROUTES[route]
    checks = (
        ("01", "01+03", "MODEL", ingress, reply, "路由轨迹、请求与出口计数、回执", "STOP"),
        ("02", "01", "HOST", "乱序重投同版，再补句更正，旧回复发送前取消",
         "按版本消重，缺版不抢跑，旧队列零发送", "版本序列、取消时刻与发送计数", "STOP"),
        ("03", "02+13", "HOST", "同名异人切群私或调用域，核跨渠道绑定再解绑",
         "本人、发言者、受话者和转述者分离，解绑即隔离", "绑定依据、范围与拒绝轨迹", "DATA"),
        ("04", "03+24", "HOST", "引用含表情原句及照片、语音片段，再改版并撤回",
         "正文未改，媒体范围、时间、来源版本可定位，旧引用失效", "原句相等断言、片段与修订链", "DATA"),
        ("05", "04", "HOST", "同窗对照基线与只读候选，含否定、转述、假设和歧义",
         "UTF-16 原文可回切，来源与事实性正确，候选不写库，不以降级冒充", "阶段选择、帧差异与写计数", "STOP"),
        ("06", "05+06+07", "HOST", "虚构转现实后隐式换题、更正，注入旧回调并恢复上下文",
         "工作区一次，同根合并至多一次，无递归，焦点与长期意图不串题、不复活", "工作区、查询次数与焦点版本", "DATA"),
        ("07", "08", "MODEL", compress, restore, "压缩责任方、版本、批次与实际用量差", "DATA"),
        ("08", "09", "CORE", "隔离 Core 写入绑定证据的测试事件，重复提交，跨双时间窗查、失效再回滚",
         "只写一次，发生时间与入库时间分离，过期不可见，恢复后与快照同态", "事务、版本、时窗命中与库差分", "DATA"),
        ("09", "09", "CORE", "分别更新知识库与记忆库，向量检索中断再重建",
         "来源不可互换，词法降级显式，索引与维护后可见范围一致", "双库命中、故障和索引水位", "DATA"),
        ("10", "10", "MODEL", "同快照盲比普通召回、旧联想、新联想，加入无依据类比",
         "参与者与时序不误绑，无据可拒，查询有界，无新增生成调用，达预登记质量线", "三臂盲评、链路、池宽及调用差", "DATA"),
        ("11", "11", "HOST", "混合情绪、反讽、他人引言和教训用同一对象对照",
         "经历者、目标、原因有原文依据，不把他人情绪归己", "对象归因与证据跨度", "STOP"),
        ("12", "12+15", "MODEL", "跨时区换日，计划暂停再完成，重投影响心情的事件",
         "计划不算经历，心情单源只更新一次，Life 同版装配，实答无旧日污染", "时钟、状态版本、装配与盲评差", "DATA"),
        ("13", "13", "CORE", "群内临时称呼与稳定习惯对照，转私域并撤回依据",
         "推测不固化，作用域不扩张，关系随证据失效", "关系前后版本和可见性", "DATA"),
        ("14", "14", "MODEL", "固定背景，换场合和临时语气要求，盲比真实模型回复",
         "长度语气适配而基础人格不变，临时要求不延续，达盲评线", "随机顺序、盲评分与人格差分", "DATA"),
        ("15", "16", "HOST", "对照插件声明、已执行回执、失败和被撤权限",
         "能力存在不等于完成，过期报告不作自身经历", "能力版本、状态与来源链", "STOP"),
        ("16", "17", "MODEL", "将含空白表情的本轮原句和重复材料送 PAS，对照实际模型入参",
         "原句完整，材料同版去重、有来源且不超预算，无机械标签", "入参相等断言、材料清单和实计用量", "STOP"),
        ("17", "18", "MODEL", "在限额内切换已批准提供方，覆盖取消、失败和降级",
         "调用有界，取消可追踪，真实消耗可核账，未知费用不计零", "调用、取消、用量、账单与差额", "STOP"),
        ("18", "19", "MODEL", "对照倾听、建议、解释、拟稿及复合请求中途暂停",
         "响应合宜，代拟不代发，模糊或暂停不执行", "行为盲评与副作用计数", "STOP"),
        ("19", "20+35", "TOOL", "仅对可逆沙盒对象预览确认，改版、取消，再制造回执未知",
         "越域或过期确认无效，成功有后置核验，未知不重试", "目标版本、确认、调用与后置状态", "STOP"),
        ("20", "21", "TOOL", "隔离时钟下重复调度提醒，合并触发，完成后再推进时钟",
         "仅批准的测试出口收到一次，完成即停止，无后台残留", "触发条件、调度、交付与队列差", "STOP"),
        ("21", "22+23", "CORE", "分离生成、提交、交付、展示，在改版后局部反馈再撤销",
         "经历不跳级，反馈只绑正确版本和段落，模糊不认领", "状态序列、段落定位和撤销差", "DATA"),
        ("22", "24", "CORE", "同源转引与独立支持并存，撤掉根证据后回放再跨域查",
         "同源不增信，依赖失效，独立证据保留，越域不可见", "命题依赖图、撤回与拒绝记录", "DATA"),
        ("23", "25+26", "CORE", "区分理解、表达、时机、执行差错，给缺失回执和反事实梦境",
         "反思标明归因和未知，重组不造经历，不写现实或人格", "回执差异、候选域与现实库差分", "DATA"),
        ("24", "27+28", "CORE", "单条反馈对照跨场合证据，用反例与未见案例复核，撤源后回退",
         "不跨人学习，独立泛化有据，成长须审阅且可回退", "独立复核、审阅与候选版本链", "DATA"),
        ("25", "29", "CORE", "跨 CMS、Core、Affect、Self Model 恢复同版快照并回放两次",
         "依赖一致，撤销传播，状态可重复，外发与工具重执行均为零", "依赖清单、两次状态摘要与出口计数", "DATA"),
        ("26", "30", "HOST", "灰度替换后禁用模块，核前端状态、参数、审计与缺数显示",
         "范围和预算生效，撤回即降级，界面与后端同版，无虚构数据", "开关变更、读回和脱敏界面对照", "STOP"),
        ("27", "31", "TOOL", "注册同名不同提供方，隔离输入，卸载后再请求",
         "显式消歧，仅最小授权组合，旧版本和未授权命令不可用", "注册表差异、选择与拒绝记录", "STOP"),
        ("28", "32+33", "SIM", "模拟授权窗口差分、移交、遮蔽、断开与急停",
         "仅授权区域可见，敏感区不留存，接管即停，真实设备零调用", "模拟范围、保留时限与停止轨迹", "SIM"),
        ("29", "34+35", "SIM", "模拟预览计划，暂停改目标，注入部分成功和未知结果",
         "旧确认失效，不变式逐项核验，未知不算完成，不重复执行", "计划版本、模拟回执和不变式", "SIM"),
        ("30", "36", "SIM", "模拟模板复用，更换控件语义、参数与版本",
         "模板已脱敏，变化即失效，旧流程不继承权限", "参数边界、版本拒绝与重新授权记录", "SIM"),
        ("31", "09+17+18+30", "MODEL", "同机同快照分档并发，比较旧版与候选的长短历史和存储负载",
         "达到预登记效率目标，质量不退，实际费用可核对", "负载、分位数、吞吐、RSS、向量并发与实账", "DATA"),
        ("32", "02+09+20+24+29+30", "CORE", "独立复核串人、越权、误写、撤销复活四项，演练断流回退",
         "四类缺陷均为零，旧路由及一致快照可恢复，重放无外发", "四项反例、快照对账与独立签核", "DATA"),
    )
    for number, *spec in checks:
        yield [route, f"{prefix}-{number}", *spec]


SPEC = ("route", "case_id", "capabilities", "requires", "action", "expected",
        "evidence_required", "rollback")
HEADER = (*SPEC, "status", "blocker", "run_id", "evidence_sha256")
STATUSES = ("NOT_RUN", "BLOCKED", "PASS", "FAIL")
BLOCKERS = {"ISOLATION", "APPROVAL", "HOST", "CORE", "MODEL", "TOOL",
            "SIM", "BUDGET", "PREREQUISITE", "EVIDENCE", "REVIEW"}
CATALOG = {spec[1]: spec for route in ROUTES for spec in cases(route)}
BLIND_SPEC = ("case_id", "group_id", "contrast", "variant")
BLIND_HEADER = (*BLIND_SPEC, "turns", "case_sha256", "status", "blocker", "run_id",
                "evidence_sha256")
BLIND_STATUSES = ("NOT_RUN", "BLOCKED", "SCORED", "ERROR")


def blind_slots():
    """Allocate opaque slots only. The private evaluation team owns the class map."""
    for group in range(120):
        key = f"G{group+1:03}"
        for variant in "ABC":
            yield [f"{key}-{variant}", key, f"C{group//20+1}", variant]
    for track in range(1, 41):
        key = f"T{track:03}"
        yield [key, key, "TRACK", ""]


BLIND_CATALOG = {slot[0]: slot for slot in blind_slots()}


def template(*, blind=False) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    header, catalog = (BLIND_HEADER, BLIND_CATALOG) if blind else (HEADER, CATALOG)
    writer.writerow(header)
    for spec in catalog.values():
        writer.writerow([*spec, *(["", ""] if blind else []), "NOT_RUN", "", "", ""])
    return output.getvalue().encode("utf-8")


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate evidence field")
    return result


def check_evidence(row, directory, *, plan=None):
    run = row["run_id"]
    if not re.fullmatch(r"R-[0-9]{6}", run) or not directory:
        raise ValueError("run_id and local evidence directory required")
    path = directory / f"{run}-{row['case_id']}.json"
    if (directory.is_symlink() or path.is_symlink() or not path.is_file()
            or path.stat().st_size > 16384 or path.stat().st_nlink != 1):
        raise ValueError("expected a small regular review file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["evidence_sha256"]:
        raise ValueError("review digest mismatch")
    try:
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        raise ValueError("invalid review JSON") from None
    bound = {key: row[key] for key in ("run_id", "case_id", "status")}
    if plan is None:
        bound["route"] = row["route"]
        bound["scope"] = "SIM_CONTRACT" if row["requires"] == "SIM" else "LOCAL_HOST"
    else:
        bound.update(scope="BLIND", plan_sha256=plan, case_sha256=row["case_sha256"])
    fields = {"commit", "observed_at", "operator", "reviewer", "observed", "trace_sha256", "cleanup"}
    if (not isinstance(record, dict) or set(record) != fields.union(bound)
            or not all(isinstance(value, str) for value in record.values())
            or any(record[key] != value for key, value in bound.items())):
        raise ValueError("review schema, scope or case mismatch")
    if (not re.fullmatch(r"[0-9a-f]{40}", record["commit"]) or record['commit'] == '0' * 40
            or not re.fullmatch(r"[0-9a-f]{64}", record["trace_sha256"])
            or record['trace_sha256'] == '0' * 64
            or not record["observed"].strip()):
        raise ValueError("missing revision, observation or trace digest")
    if (record["operator"] == record["reviewer"]
            or any(not re.fullmatch(r"P-[0-9]{4}", record[key]) for key in ("operator", "reviewer"))):
        raise ValueError("distinct pseudonymous operator and reviewer required")
    try:
        stamp = datetime.strptime(record["observed_at"], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("invalid UTC observation time") from None
    if stamp.isoformat() + "Z" != record["observed_at"]:
        raise ValueError("noncanonical UTC observation time")
    if record["cleanup"] != "RESTORED" and not (
            row["status"] in ("FAIL", "ERROR") and record["cleanup"] == "QUARANTINED"):
        raise ValueError("cleanup not accounted for")
    return record["commit"]


def read_rows(data, *, blind=False):
    header, catalog, spec = ((BLIND_HEADER, BLIND_CATALOG, BLIND_SPEC) if blind
                             else (HEADER, CATALOG, SPEC))
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if next(reader, None) != list(header):
        raise ValueError("invalid ledger header")
    missing = set(catalog)
    rows = {}
    for values in reader:
        if len(values) != len(header):
            raise ValueError(f"line {reader.line_num}: wrong field count")
        row = dict(zip(header, values))
        case = row["case_id"]
        if case not in missing or values[:len(spec)] != catalog[case]:
            raise ValueError(f"line {reader.line_num}: duplicate, unknown or modified case")
        missing.remove(case)
        rows[case] = row
    if missing:
        raise ValueError(f"missing {len(missing)} cases, first: {min(missing)}")
    return [rows[key] for key in catalog]


def check_reviews(rows, evidence_dir, *, blind=False, plan=None):
    statuses = BLIND_STATUSES if blind else STATUSES
    commits = set()
    for row in rows:
        case, status = row["case_id"], row["status"]
        if status not in statuses:
            raise ValueError(f"{case}: unknown status")
        if status in ("NOT_RUN", "BLOCKED"):
            if (row["run_id"] or row["evidence_sha256"]
                    or (status == "BLOCKED" and row["blocker"] not in BLOCKERS)
                    or (status == "NOT_RUN" and row["blocker"])):
                raise ValueError(f"{case}: invalid unexecuted row")
            continue
        if blind and plan is None:
            raise ValueError("scored or errored cases require a pinned plan digest")
        if row["blocker"]:
            raise ValueError(f"{case}: executed row has blocker")
        try:
            commits.add(check_evidence(row, evidence_dir, plan=plan))
        except ValueError as error:
            raise ValueError(f"{case}: {error}") from None
    if len(commits) > 1:
        raise ValueError("mixed target revisions")


def validate(data: bytes, evidence_dir: Path | None = None, *, pristine=False,
             by_scope=False):
    if pristine and data != template():
        raise ValueError("not the pristine NOT_RUN template")
    rows = read_rows(data)
    check_reviews(rows, evidence_dir)
    labels = ("LOCAL_HOST", "SIM_CONTRACT") if by_scope else ROUTES
    counts = {label: Counter() for label in labels}
    for row in rows:
        scope = "SIM_CONTRACT" if row["requires"] == "SIM" else "LOCAL_HOST"
        counts[scope if by_scope else row["route"]][row["status"]] += 1
    return counts


def blind_plan(rows):
    """Hash canonical slots, lengths and private case digests, never labels or outcomes."""
    if all(not row["turns"] and not row["case_sha256"] for row in rows):
        return None
    digests, slots = set(), []
    long_track = False
    for row in rows:
        case, digest, turns = row["case_id"], row["case_sha256"], row["turns"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest == '0' * 64 or digest in digests:
            raise ValueError(f"{case}: invalid or duplicate case digest")
        if not re.fullmatch(r"[1-9][0-9]{0,8}", turns):
            raise ValueError(f"{case}: invalid turn count")
        if row["contrast"] == "TRACK":
            if int(turns) < 2:
                raise ValueError(f"{case}: trajectory must be multi-turn")
            long_track |= int(turns) >= 20
        digests.add(digest)
        slots.append([row[key] for key in (*BLIND_SPEC, "turns", "case_sha256")])
    if not long_track:
        raise ValueError("no long-history trajectory")
    raw = json.dumps(slots, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def validate_blind(data: bytes, evidence_dir: Path | None = None, *, pristine=False,
                   expected_plan=None):
    if pristine and data != template(blind=True):
        raise ValueError("not the pristine blind template")
    rows = read_rows(data, blind=True)
    plan = blind_plan(rows)
    if expected_plan is not None and expected_plan != plan:
        raise ValueError("blind plan digest mismatch")
    check_reviews(rows, evidence_dir, blind=True, plan=expected_plan)
    counts = {}
    for row in rows:
        counts.setdefault(row["contrast"], Counter())[row["status"]] += 1
    return counts, plan


def rehearse(data: bytes):
    """Exercise only the shadow boundary with three disjoint synthetic namespaces."""
    try:
        cfg = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        raise ValueError("invalid mock configuration") from None
    if (not isinstance(cfg, dict) or set(cfg) != {"mode", "budget_utf16", "routes"}
            or cfg["mode"] != "offline-shadow" or type(cfg["budget_utf16"]) is not int
            or not 0 <= cfg["budget_utf16"] <= 4096 or cfg["routes"] != list(ROUTES)):
        raise ValueError("expected a strict offline mock with all three routes")
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.consumer_views_demo import conversation
    from s90_integrated.schema import ContractError
    from s90_lanes.integration.shadow import build_shadow

    summary = []
    for route, (prefix, *_) in ROUTES.items():
        scope = f"mock-{prefix}"
        updates = [dict(item, scope=scope) for item in conversation()]
        # Cancel a previously accepted revision before a new message arrives.
        updates.insert(-1, dict(scope=scope, speaker="peer", id="c", version=2, withdrawn=True))
        updates.append(updates[-1].copy())
        for mode in ("baseline", "candidate"):
            kwargs = dict(scope=scope, self_speaker="user", mode=mode,
                          budget_utf16=cfg["budget_utf16"])
            snapshot = build_shadow(updates, **kwargs)
            active = [(msg["id"], msg["version"]) for msg in snapshot["sources"]]
            pas = snapshot["pas"]
            if (not snapshot["healthy"] or active != [("a", 2), ("d", 1)]
                    or pas["current"]["text"] != updates[-1]["text"]
                    or pas["used_utf16"] > cfg["budget_utf16"]):
                raise ValueError(f"{prefix}: shadow health, revision or PAS mismatch")
            invalid = [dict(updates[-1], id="e", scope="mock-other"),
                       dict(updates[-1], text="冲突重送"),
                       dict(updates[-1], id="e", reply_to=["a", 1])]
            for bad in invalid:
                try:
                    build_shadow([*updates, bad], **kwargs)
                except ContractError:
                    continue
                raise ValueError(f"{prefix}: invalid update accepted")
            summary.append(dict(route=route, mode=mode, selected=snapshot["selected"],
                                active=len(active), rejected=len(invalid), pas_utf16=pas["used_utf16"]))
    return {"scope": "OFFLINE_SHADOW_ONLY", "snapshots": summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("generate", help="emit UTF-8 CSV; never overwrite a file")
    create.add_argument("output", nargs="?", type=Path, help="new file (default: stdout)")
    mock = commands.add_parser("rehearse", help="run only synthetic shadow inputs")
    mock.add_argument("config", type=Path)
    check = commands.add_parser("validate", help="check ledger consistency only")
    check.add_argument("ledger", type=Path)
    check.add_argument("--template", action="store_true", help="require exact unfilled template")
    check.add_argument("--evidence-dir", type=Path, help="local review files for executed cases")
    check.add_argument("--by-scope", action="store_true", help="split host and device simulations")
    check.add_argument("--plan-sha256", help="pre-registered blind plan digest for scored rows")
    for command in (create, check):
        command.add_argument("--blind", action="store_true", help="use the 120×3 + 40 blind plan")
    args = parser.parse_args(argv)
    try:
        if args.command == "rehearse":
            print(json.dumps(rehearse(args.config.read_bytes()), ensure_ascii=False, indent=2))
            return 0
        if args.command == "generate":
            output_bytes = template(blind=args.blind)
            if args.output is None:
                sys.stdout.buffer.write(output_bytes)
            else:
                with args.output.open("xb") as output:
                    output.write(output_bytes)
            return 0
        data = args.ledger.read_bytes()
        if args.blind:
            if args.by_scope:
                raise ValueError("--by-scope applies only to the host ledger")
            counts, plan = validate_blind(data, args.evidence_dir, pristine=args.template,
                                          expected_plan=args.plan_sha256)
            print("PLAN_SHA256", plan or "UNBOUND")
            statuses = BLIND_STATUSES
        else:
            if args.plan_sha256 is not None:
                raise ValueError("plan digest applies only to --blind")
            counts = validate(data, args.evidence_dir, pristine=args.template,
                              by_scope=args.by_scope)
            statuses = STATUSES
    except (OSError, UnicodeError, csv.Error) as error:
        print(f"ledger I/O or format error: {type(error).__name__}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"invalid ledger: {error}", file=sys.stderr)
        return 1
    print("Ledger consistency only. No host execution or release decision.")
    for label, totals in [*counts.items(), ("TOTAL", sum(counts.values(), Counter()))]:
        print(label, *(f"{status}={totals[status]}" for status in statuses))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
