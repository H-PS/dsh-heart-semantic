"""Run the local lane matrix and publish aggregate results outside all worktrees."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .matrix import (DEFAULT_ROUTES, PINS, PROJECT_PINS, ROUND4_PINS, ablate_a, accepted_lanes,
                     experiment, latest_lanes)
from .panel import BOUNDARIES, ENGINE_PROJECTION, FACADE, RANKED
from .trial import _git


def _value(number, signed=False):
    if number is None:
        return "—"
    if isinstance(number, int):
        return f"{number:+d}" if signed else str(number)
    return f"{number:+.6f}" if signed else f"{number:.6f}"


def _row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def _hit_changes(moves):
    gains = sum(v.get("hit", 0) for k, v in moves.items() if k != "hit")
    lost = sum(n for k, n in moves.get("hit", {}).items() if k != "hit")
    return f"{gains}/{lost}"


def _pool_table(comparisons):
    lines = ["", "## 候选变化是否传递到选择", "",
             "只列出业务基线或前版对四路合并的同入口投影变化。两类候选均按场去重。"
             "每格依次给出总数增减、集合改变的场数、其中谓词和角色选择未变的场数、"
             "新可达和失去的标注数。选择只比较最终谓词及精确角色集合，不计属性和顺序。"
             "严格事件按同一标注谓词配对，要求角色无漏报且无误报。", "",
             _row("对照 → 实验", "谓词候选", "论元候选", "选择变化场数", "严格事件新增/丢失"),
             _row(*(["---"] * 5))]
    for diff in comparisons:
        if (diff["same_projection"] or not diff["before"].startswith(("base/", "previous/"))
                or not diff["after"].startswith("ABCD/")):
            continue
        pools = diff["pool_changes"]
        cells = []
        for key in ("predicate", "argument"):
            item = pools[key]
            cells.append("—" if item is None else
                         f"{item['size_delta']:+d} / {item['changed']} / {item['changed_without_selection']}"
                         f" / {item['gained']} / {item['lost']}")
        lines.append(_row(f"{diff['before']} → {diff['after']}", *cells, pools["selection_changed"],
                          _hit_changes(diff["strict_moves"])))
    return lines if len(lines) > 6 else []


def _checks_table(report):
    from .matrix import MODULES

    status = "通过" if report["checks_passed"] else "未通过"
    coverage = ("每个成功检出的组合都运行相同模块。" if "presence" in report or "a_sequence" in report else
                "只检验两端、业务基线和部分合并，中间版本组合只做 dev 评测。")
    lines = ["", "## 合并兼容性", "",
             f"控制器模块逐一运行，结论为{status}。单元格为测试数及退出码。"
             f"空跑、跳过和无法解析的结果均不计通过。{coverage}", "",
             _row("组合", *MODULES), _row(*(["---"] * (len(MODULES) + 1)))]
    cases = {}
    for name in report["plan"]:
        if name.startswith("new-"):
            continue
        cells = []
        for module in MODULES:
            check = report["checks"].get(name, {}).get(module)
            if not check:
                cells.append("未运行")
                continue
            mark = "" if check["passed"] else " 未通过"
            cells.append(f"{_value(check['tests'])} / {check['rc']}{mark}")
            for case in check["failed_cases"]:
                cases.setdefault((module, case), []).append(name)
        lines.append(_row(name, *cells))
    lines.append("")
    for (module, case), names in cases.items():
        lines.append(f"- {module} 的 {case} 在 {'、'.join(names)} 未通过。")
    return lines


def _factorial_table(analyses):
    lines = ["", "## 固定其余三路后逐路升级", "",
             "四路均在场。previous 全部使用旧版，new-AC 只升级 A 和 C，ABCD 全部升级。"
             "每路在另三路的 8 种版本组合下逐一对照。角色 F1 贡献按 24 种升级顺序平均，"
             "相加等于同入口从全旧到全新的差值。合并顺序始终为 A、B、C、D。", "",
             "若旧版缺少完整投影入口，该入口固定新版 A，只比较 B、C、D 的 6 种升级顺序。"
             "两版均支持的入口一律比较四路。投影变化列按 A/B/C/D 顺序列出每路改变评分投影的次数。"
             "最后一列统计单路增量随其他路版本变化的指标数，详见 JSON 的 factorial。", "",
             _row("入口", "角色 F1 Δ", "A 贡献", "B 贡献", "C 贡献", "D 贡献", "投影变化次数", "受组合影响的指标"),
             _row(*(["---"] * 8))]
    for key, analysis in analyses.items():
        if not analysis["complete"]:
            lines.append(_row(key, "缺少组合", *(["—"] * 6)))
            continue
        role = analysis["effects"]["role_f1"]
        changed = analysis["projection_changes"]
        changes = "/".join(f"{len(changed[k])}" if k in changed else "—" for k in "ABCD")
        lines.append(_row(key, _value(role["delta"], True),
                          *(_value(role["contributions"].get(k), True) for k in "ABCD"),
                          changes, len(analysis["context_sensitive"])))
    lines += ["", "各组合的固定提交、计时、权重和误差桶见 matrix.json。下表保留两端和独立检出的入口。"]
    return lines


def markdown(report):
    if "a_sequence" in report:
        return _ablation_summary(report)
    if "presence" in report:
        return _default_summary(report)
    counts = report["protocol"]["counts"]
    status = {True: "与原始外部 B 一致", False: "出现变化", None: "未完成核对"}
    pins = "，".join(f"{k} {v}" for k, v in report["accepted"].items())
    card = "R4 公共 API 卡片" if report.get("round4") else "历史验收卡片"
    paired = [d for d in report["comparisons"] if not d["before"].startswith(("base/", "ABCD/", "previous/"))
              and d["after"].startswith("ABCD/")]
    lines = ["# 四路语义改动的 dev 对照", "",
             f"业务基线 {report['base']}，实验工具 {report['lab']}，使用{card}。{pins}。",
             f"每臂 {counts['samples']} 场、{counts['families']} 个家族、{counts['turns']} 轮、"
             f"{counts['roles']} 个标注角色。20 轮及以上对话 {counts['long']} 场。"
             "每臂新建 CPU 进程，每场调用一次。仅为开发集诊断，不签发生产放行。",
             f"合并前后的默认评分投影{status[report['default_intact']]}。"
             "ABCD 表示四路代码共同检出。+A-history 仅执行历史回指。", ""]
    if report.get("previous"):
        previous = "，".join(f"{k} {v}" for k, v in report["previous"].items())
        lines.append(f"previous 表示本轮重新合并并实测的前版四路提交，{previous}。")
    if any("+A-joint" in key for key in report["arms"]):
        lines += ["+A-joint 对同一次解码执行来源、事实性、修订和历史投影。只核对记忆资格标记，无实际写入。"
                  "保留资格须有上游显式授权、原角色、本人陈述和体貌证据，计数须与诊断一致。"
                  "B 的体貌标签仅在原文复算与既有证据跨度完全一致时补齐。", ""]
    if report.get("chain"):
        lines += ["CB-bind 将 C 一次边界搜索导出的所有候选原样交给 B 绑定，"
                  "CB-bind+A-joint 再执行一次 A 投影。两者使用相同的两份权重。"
                  "单独的 C 或 B 只用其中一份，跨入口对照的调用次数相同，计算成本另列。", ""]
    if paired:
        identical = sum(d["same_projection"] for d in paired)
        lines.append(f"部分合并与四路合并后的同入口比较中，{identical}/{len(paired)} 组评分投影一致。")
    for diff in report["comparisons"]:
        if diff["before"].startswith("base/") and diff["after"].startswith("ABCD/"):
            role = diff["metrics"]["role_f1"]
            lines.append(f"- {diff['after'].split('/')[1]} 的角色 F1 从 {_value(role['baseline'])} "
                         f"到 {_value(role['candidate'])}，变化 {_value(role['delta'], True)}。")
    for name, conflict in report["conflicts"].items():
        paths = "、".join(conflict["paths"])
        lines.append(f"- {name} 在合入 {conflict['lane']} 时冲突，已回退且未评分。涉及 {paths}。")

    if "checks" in report:
        lines += _checks_table(report)
    if "factorial" in report:
        lines += _factorial_table(report["factorial"])
    lines += _pool_table(report["comparisons"])
    if report.get("chain"):
        lines += ["", "## 记忆资格与来源核验", "",
                  "资格只计显式 true，未选中和缺失字段仍按冻结评分器计错。"
                  "错误授予按金标否定、无标签、谓词未匹配分列。来源跨度按轮次与 UTF-16 边界精确匹配。", "",
                  _row("入口", "正例命中/标注", "非正例授权", "资格总错", "来源跨度命中/标注"),
                  _row(*(["---"] * 5))]
        for name, arm in report["arms"].items():
            if not name.startswith(("ABCD/", "previous/")):
                continue
            if name.split("/")[1] not in ("s90-engine", "B-bind", "C-boundary", "CB-bind") and not name.endswith("+A-joint"):
                continue
            counts = arm["eligibility"]
            sources = arm["source_spans"]
            other = "/".join(str(counts[k]) for k in ("false_positive", "unlabelled", "wrong_predicate"))
            lines.append(_row(name, f"{counts['retained']}/{counts['positive']}", other,
                              arm["metrics"]["attribute_misses"]["memory_eligible"],
                              f"{sources['hit']}/{sum(sources.values())}"))

    focus = [d for d in report["comparisons"] if d["before"].startswith("previous/")
             or (d["before"].startswith("ABCD/") and d["after"].endswith(("+A-joint", "/CB-bind")))]
    if focus:
        lines += ["", "## 版本变化与完整投影", "",
                  "版本对照均在四路合并后使用相同入口。误报为预测角色数减精确命中数。"
                  "属性列为两侧都选中对应谓词的标注事件上，纠正数 / 新错数。"
                  "括号内是共同选中数，分母为零时不作判断。事实性优先读取 factuality，"
                  "状态优先读取 status，可能受未决标记影响。", "",
                  _row("对照 → 实验", "候选 R Δ", "论元覆盖 Δ", "角色 F1 Δ", "误报 Δ",
                       "事实性", "状态", "来源", "来源跨度", "记忆资格"),
                  _row(*(["---"] * 10))]
        for diff in focus:
            metrics = diff["metrics"]
            false_positives = metrics["role_predicted"]["delta"] - metrics["role_hit"]["delta"]
            fields = []
            for key in ("factuality", "matched_status", "source", "source_span", "memory_eligible"):
                info = diff["attribute_changes"][key]
                fields.append(f"{info['corrected']}/{info['regressed']} ({info['both_selected']})"
                              if info["both_selected"] else "—")
            lines.append(_row(f"{diff['before']} → {diff['after']}",
                              *(_value(metrics[key]["delta"], True) for key in
                                ("predicate_candidate_recall", "argument_oracle_coverage", "role_f1")),
                              _value(false_positives, True), *fields))
        lines += ["", "## 误报与家族敏感性", "",
                  "只展示评分投影变化的对照。角色误报按无事件对话、谓词错误、角色不存在、"
                  "论元轮次错误、同轮跨度错误分桶。来源跨度错误按未选谓词、未给跨度、"
                  "轮次错误、同轮重叠、同轮不相交分桶。两类数字均为后者减前者。", "",
                  "家族列按角色 F1 上升、下降、持平和无标注角色统计。每次移除整个家族后重新计算"
                  "两侧微平均 F1，给出差值极值，仅反映本批开发样本的敏感性。", "",
                  _row("对照 → 实验", "角色误报 Δ", "来源跨度错误 Δ", "家族 ↑/↓/=/无", "移除一家族后 Δ 范围"),
                  _row(*(["---"] * 5))]
        for diff in focus:
            if diff["same_projection"]:
                continue
            effect = diff["family_effect"]
            counts = "/".join(str(effect[k]) for k in ("improved", "regressed", "unchanged", "no_gold"))
            bounds = " 至 ".join(_value(effect[k], True) for k in ("leave_one_out_min", "leave_one_out_max"))
            lines.append(_row(f"{diff['before']} → {diff['after']}",
                              _changes(diff["false_positives"], ("negative", "wrong_predicate", "absent_label",
                                                                "wrong_turn", "wrong_span")),
                              _changes(diff["source_spans"], ("no_predicate", "missing", "other_turn",
                                                             "overlap", "disjoint")), counts, bounds))

    lines += ["", "## 配对差值", "",
              "后者减前者。命中增减按同一标注角色逐个配对。误差减少为负数。缺测用 — 表示。",
              "前四个误差桶依次为无候选、有候选未选中、缺论元、可达但错选。后三个为事实性、来源和记忆资格错误。", "",
              _row("对照 → 实验", "角色 F1", "历史 F1", "严格事件", "新增/丢失命中", "角色误差 Δ", "属性误差 Δ", "同投影"),
              _row(*(["---"] * 8))]
    for diff in report["comparisons"]:
        lines.append(_row(f"{diff['before']} → {diff['after']}",
                          *(_value(diff["metrics"][key]["delta"], True)
                            for key in ("role_f1", "historical_role_f1", "strict_complete_event_accuracy")),
                          _hit_changes(diff["role_moves"]),
                          _changes(diff["role_misses"], ("no_candidate", "not_selected", "no_argument", "wrong_choice")),
                          _changes(diff["attribute_misses"], ("factuality", "source", "memory_eligible")),
                          "是" if diff["same_projection"] else "否"))

    lines += _measurements_table(report["arms"])
    return "\n".join(lines) + "\n"


def _measurements_table(arms):
    fields = ("predicate_candidate_recall", "argument_oracle_coverage", "role_precision", "role_recall",
              "role_f1", "historical_role_precision", "historical_role_recall",
              "strict_complete_event_accuracy", "refusal_rate")
    lines = ["", "## 入口实测", "",
              "耗时为每场 CPU 毫秒，内存为进程峰值 MiB。单遍测量，耗时受本机负载影响。", "",
              _row("配置/入口", "候选 R", "论元覆盖", "角色 P", "角色 R", "角色 F1",
                   "历史 P", "历史 R", "严格事件", "拒绝率", "CPU p50/p95", "内存"),
              _row(*(["---"] * 12))]
    for name, arm in arms.items():
        if name.startswith("new-"):
            continue
        perf = arm["performance"]
        lines.append(_row(name, *(_value(arm["metrics"][key]) for key in fields),
                          f"{perf['cpu_ms_p50']:.2f}/{perf['cpu_ms_p95']:.2f}",
                          f"{perf['peak_rss_bytes'] / 2**20:.1f}"))
    return lines


def _changes(group, keys):
    return " / ".join(_value(group[k]["delta"], True) for k in keys)


def _ablation_summary(report):
    counts = report["protocol"]["counts"]
    sequence = report["a_sequence"]
    status = {True: "一致", False: "有变化", None: "未完成"}
    lines = ["# A 单路消融与角色 F1 归因", "",
             f"业务基线 {report['base']}，工具 {report['lab']}。每次在独立副本中仅合入一个 A 版本。"
             f"公开 dev 共 {counts['samples']} 场、{counts['families']} 家族、{counts['turns']} 轮、"
             f"{counts['roles']} 个角色，至少 20 轮的对话有 {counts['long']} 场。"
             "每臂每场调用一次，未做独立未见集验收。allow_external_ready=false。", "",
             "s90-engine 使用候选模式的默认参数。s90-integrated 和 external_b 与未合入 A 时的 "
             f"external_b 评分投影{status[report['default_intact']]}。"
             f"无配置 analyze_dialogue 与自身基线的评分投影{status[report['facade_intact']]}。", "",
             _row("版本", "A 提交", *DEFAULT_ROUTES, "引擎相邻 Δ", "引擎投影相同"),
             _row(*(["---"] * (4 + len(DEFAULT_ROUTES))))]
    paired = {(d["before"], d["after"]): d for d in report["comparisons"]}
    last = None
    for name, pin in sequence.items():
        scores = [report["arms"].get(f"{name}/{key}", {}).get("metrics", {}).get("role_f1")
                  for key in DEFAULT_ROUTES]
        diff = paired.get((f"{last}/s90-engine", f"{name}/s90-engine"))
        lines.append(_row(name, pin or "未合入", *map(_value, scores),
                          _value(diff["metrics"]["role_f1"]["delta"], True) if diff else "—",
                          ("是" if diff["same_projection"] else "否") if diff else "—"))
        last = name
    for name, conflict in report["conflicts"].items():
        lines += ["", f"{name} 合并冲突，已回退，未评分。涉及 {'、'.join(conflict['paths'])}。"]

    focus = [("base/s90-engine", "A/s90-engine")]
    if "A/" + RANKED in report["arms"]:
        focus.extend([("base/s90-engine", "A/" + RANKED), ("A/" + RANKED, "A/" + BOUNDARIES),
                      ("A/" + BOUNDARIES, "A/s90-engine")])
        lines += ["", "终点 A 另跑两组内部对照。ranked 关闭边界细化和角色绑定，boundaries 仅开启边界细化。"
                  "二者绕过公开视图构造，耗时不能直接作为公开入口加速量。"]
    lines += ["", "## 引擎变化", "",
              "命中与严格事件分别列出新增/丢失。误报按完整谓词、角色和跨度配对。"
              "属性列只统计双方均选中的标注谓词，列出纠正/退化。", "",
              _row("对照 → 实验", "投影相同", "F1 Δ", "命中", "误报移除/新增", "严格事件",
                   "事实性", "来源", "记忆资格", "匹配状态"), _row(*(["---"] * 10))]
    for pair in focus:
        if pair not in paired:
            continue
        diff = paired[pair]
        extras = diff["role_effect"]["extras"].values()
        counts_fp = "/".join(str(sum(row[key] for row in extras)) for key in ("removed", "added"))
        attrs = [diff["attribute_changes"][k] for k in ("factuality", "source", "memory_eligible", "matched_status")]
        lines.append(_row(" → ".join(pair), "是" if diff["same_projection"] else "否",
                          _value(diff["metrics"]["role_f1"]["delta"], True), _hit_changes(diff["role_moves"]),
                          counts_fp, _hit_changes(diff["strict_moves"]),
                          *(f"{a['corrected']}/{a['regressed']}" if a["both_selected"] else "—" for a in attrs)))

    total = paired.get(focus[0])
    if total is not None:
        lines += _bucket_table(total)
    if "checks" in report:
        lines += _checks_table(report)
    lines += _measurements_table(report["arms"])
    return "\n".join(lines) + "\n"


def _bucket_table(diff):
    effect = diff["role_effect"]
    lines = ["", "## 未合入 A 到终点 A 的 s90-engine 角色误差", "",
             "令 H 为命中数，D 为标注数加预测数。微平均 F1 为 2H/D。前后两端通分后，"
             "每个净新增命中的分子权重为 D₀+D₁−H₀−H₁，每个净移除误报的权重为 H₀+H₁。"
             "漏报之间的迁移改变桶总数，直接贡献为零。各项显示九位小数，精确分子保存在 matrix.json。", "",
             _row("类别", "误差桶", "前", "后", "修复或移除", "丢失或新增", "F1 贡献"), _row(*(["---"] * 7))]
    for group, label, scores, gain, loss in (("misses", "漏报", "role_misses", "repaired", "lost"),
                                             ("extras", "误报", "false_positives", "removed", "added")):
        for key, item in effect[group].items():
            counts = diff[scores][key]
            lines.append(_row(label, key, counts["baseline"], counts["candidate"],
                              item[gain], item[loss], f"{item['contribution']:+.9f}"))
    migrations = [f"{old} → {new} 共 {n} 个" for old, counts in diff["role_moves"].items()
                  for new, n in counts.items() if old != new and "hit" not in (old, new)]
    lines += ["", f"合计 {effect['numerator']}/{effect['denominator']}，F1 变化 {effect['delta']:+.9f}。"]
    if migrations:
        lines.append("仍未命中的角色中，" + "，".join(migrations) + "。")
    pools = diff["pool_changes"]
    for kind, title in (("predicate", "谓词"), ("argument", "论元")):
        pool = pools[kind]
        if pool is not None:
            lines.append(f"{title}候选集合改变 {pool['changed']} 场，新增可达 {pool['gained']} 个，"
                         f"失去 {pool['lost']} 个。")
    if not any(item["action"] in ("lost", "added") for item in effect["details"]):
        return [*lines, "", "没有丢失角色命中或新增角色误报。"]
    lines += ["", "下表按角色列出损失，跨轮指论元在谓词之前。误报的共同谓词指两侧均选中了该谓词。", "",
              _row("变化", "误差桶", "域", "角色", "跨度", "共同谓词", "数量"), _row(*(["---"] * 7))]
    for item in effect["details"]:
        if item["action"] not in ("lost", "added"):
            continue
        shared = {None: "—", True: "是", False: "否"}[item["shared_predicate"]]
        lines.append(_row("丢失命中" if item["action"] == "lost" else "新增误报", item["bucket"],
                          item["domain"], item["role"], "跨轮" if item["scope"] == "history" else "本轮",
                          shared, item["count"]))
    return lines


def _default_summary(report):
    protocol = report["protocol"]
    counts = protocol["counts"]
    pins = "，".join(f"{k} {report['accepted'][k]}" for k in "ABCD")
    status = {True: "完全一致", False: "存在差异", None: "未完成核对"}[report["default_intact"]]
    lines = ["# 默认入口的冻结 dev 对照", "",
             f"业务基线 {report['base']}，工具 {report['lab']}。{pins}。",
             f"每臂 {counts['samples']} 场、{counts['families']} 家族、{counts['turns']} 轮、"
             f"{counts['roles']} 个角色，其中至少 20 轮的对话有 {counts['long']} 场。"
             f"共实测 {len(report['arms'])} 臂，完成 {len(report['comparisons'])} 组配对。",
             "独立临时副本按 A、B、C、D 顺序合入所列分支。每臂独立 CPU 进程，每场调用一次。"
             "仅作开发诊断。allow_external_ready=false。", "",
             "s90-integrated 是解码器的默认路由，s90-engine 显式选择候选流水线，"
             "analyze-default 直接调用无配置的 analyze_dialogue。"
             f"各组合的 s90-integrated 和 external_b 相对基线 external_b 的评分投影{status}。"
             "显式 A-joint 和 s90-engine+A-joint 单列。", "",
             _row("角色 F1", "基线", "仅 A", "四路", "仅 A Δ", "四路 Δ", "BCD 加 A Δ"),
             _row(*(["---"] * 7))]
    paired = {(d["before"], d["after"]): d for d in report["comparisons"]}
    for key in DEFAULT_ROUTES:
        scores = [report["arms"].get(f"{n}/{key}", {}).get("metrics", {}).get("role_f1")
                  for n in ("base", "A", "ABCD")]
        changes = []
        for old, new in (("base", "A"), ("base", "ABCD"), ("BCD", "ABCD")):
            diff = paired.get((f"{old}/{key}", f"{new}/{key}"))
            changes.append(_value(diff["metrics"]["role_f1"]["delta"], True) if diff else "—")
        lines.append(_row(key, *map(_value, scores), *changes))
    for name, conflict in report["conflicts"].items():
        lines += ["", f"{name} 合入 {conflict['lane']} 时冲突，已回退，未评分。涉及 {'、'.join(conflict['paths'])}。"]
    lines += ["", "## 各路对角色 F1 的贡献", "",
              "从业务基线开始，每一路分别在其余三路的 8 种组合上加入。"
              "按全部 24 种加入顺序平均增量，贡献相加等于四路总变化，表中显示六位小数。"
              "最后一列按 A/B/C/D 列出改变评分投影的次数。缺组合时停止归因。", "",
              _row("入口", "A", "B", "C", "D", "投影变化次数"), _row(*(["---"] * 6))]
    for key, analysis in report["presence"].items():
        if not analysis["complete"]:
            lines.append(_row(key, "缺少组合", *(["—"] * 4)))
            continue
        credit = analysis["effects"]["role_f1"]["contributions"]
        changes = "/".join(str(len(analysis["projection_changes"][lane])) for lane in "ABCD")
        lines.append(_row(key, *(f"{credit[lane]:+.6f}" for lane in "ABCD"), changes))
    lines += ["", "误差桶、显式投影、记忆资格和来源跨度见 [findings.md](findings.md)。"
              "权重、冷启动、分长度计时、分域和逐角色对照见 [matrix.json](matrix.json)。"]
    if "checks" in report:
        lines += _checks_table(report)
    lines += _pool_table(report["comparisons"])
    lines += _measurements_table(report["arms"])
    return "\n".join(lines) + "\n"


def default_findings(report):
    """Separate default entry effects, explicit projections and changes to existing grants."""
    lines = ["# 默认入口的角色误差、记忆与来源", "",
             f"同一冻结 dev，业务基线 {report['base']}。提交和运行情况见 [summary.md](summary.md)。"
             "A-joint 调用 predict，s90-engine+A-joint 对同次引擎结果执行 project_decoded。"
             "仅核验输出的资格标记，无真实记忆读写。allow_external_ready=false。", "",
             "## 相对业务基线的净变化", "",
             "角色和严格事件按同一标注逐项配对，报告新增命中/丢失命中。"
             "漏报依次为无候选、候选未选中、缺论元、可达但错选。属性错误依次为事实性、来源、记忆资格。"
             "末列每次去掉一个完整家族后重新计算微平均角色 F1 差值。", "",
             _row("组合/入口", "角色", "严格事件", "误报 Δ", "漏报 Δ", "属性错误 Δ", "去一家族后 F1 Δ"),
             _row(*(["---"] * 7))]
    for diff in report["comparisons"]:
        group, route = diff["after"].split("/")
        if (group not in ("A", "ABCD") or route not in DEFAULT_ROUTES
                or diff["before"] != "base/" + route):
            continue
        bounds = " 至 ".join(_value(diff["family_effect"][key], True)
                            for key in ("leave_one_out_min", "leave_one_out_max"))
        fp_delta = diff["metrics"]["role_predicted"]["delta"] - diff["metrics"]["role_hit"]["delta"]
        lines.append(_row(diff["after"], _hit_changes(diff["role_moves"]), _hit_changes(diff["strict_moves"]),
                          _value(fp_delta, True),
                          _changes(diff["role_misses"], ("no_candidate", "not_selected", "no_argument", "wrong_choice")),
                          _changes(diff["attribute_misses"], ("factuality", "source", "memory_eligible")), bounds))
    lines += ["", "## 单独加入 A 时的变化", "",
             "各列固定其余分支，报告加入 A 后的角色 F1 差值。括号内为谓词或角色选择改变的场数。", "",
             _row("原组合", *DEFAULT_ROUTES), _row(*(["---"] * (1 + len(DEFAULT_ROUTES))))]
    paired = {(d["before"], d["after"]): d for d in report["comparisons"]}
    for name in report["plan"]:
        if "A" in name:
            continue
        after = "A" if name == "base" else "A" + name
        cells = []
        for key in DEFAULT_ROUTES:
            diff = paired.get((f"{name}/{key}", f"{after}/{key}"))
            cells.append("—" if not diff else
                         f"{diff['metrics']['role_f1']['delta']:+.6f} ({diff['pool_changes']['selection_changed']})")
        lines.append(_row(name + " → " + after, *cells))

    lines += ["", "## 漏报与误报", "",
              "漏报依次为无谓词候选、候选未选中、缺论元、可达但错选。"
              "误报依次为无事件对话、谓词错误、无此角色、跨轮错误、同轮跨度错误。", "",
              _row("组合/入口", "角色 F1", "命中/误报/漏报", "四类漏报", "五类误报", "历史命中/预测/标注"),
              _row(*(["---"] * 6))]
    focus = {}
    for path, arm in report["arms"].items():
        group, key = path.split("/")
        if key == "s90-engine" or (group in ("base", "A", "BCD", "ABCD")
                                   and key in ("s90-integrated", FACADE, "A-joint", ENGINE_PROJECTION)):
            focus[path] = arm

    def joined(group, *keys):
        return "/".join(str(group[k]) for k in keys)

    for name, arm in focus.items():
        m = arm["metrics"]
        hits = m["role_hit"]
        lines.append(_row(name, _value(m["role_f1"]),
                          f"{hits}/{m['role_predicted'] - hits}/{m['role_gold'] - hits}",
                          joined(m["role_misses"], "no_candidate", "not_selected", "no_argument", "wrong_choice"),
                          joined(arm["false_positives"], "negative", "wrong_predicate", "absent_label",
                                 "wrong_turn", "wrong_span"),
                          joined(m, "historical_role_hit", "historical_role_predicted", "historical_role_gold")))
    lines += ["", "## 记忆资格与来源", "",
              "资格只统计显式 true。非正例按明确否定、无标签、未匹配谓词分列。"
              "属性错误包含字段缺失和谓词未选中，依次列出事实性、来源类别、记忆资格。"
              "来源跨度按 UTF-16 精确命中、谓词未选中、跨度缺失、错轮、重叠、不相交分列。", "",
              _row("组合/入口", "资格命中/正例", "非正例授权", "三类属性错误", "来源跨度"), _row(*(["---"] * 5))]
    for name, arm in focus.items():
        lines.append(_row(name, joined(arm["eligibility"], "retained", "positive"),
                          joined(arm["eligibility"], "false_positive", "unlabelled", "wrong_predicate"),
                          joined(arm["metrics"]["attribute_misses"], "factuality", "source", "memory_eligible"),
                          joined(arm["source_spans"], "hit", "no_predicate", "missing", "other_turn",
                                 "overlap", "disjoint")))
    lines += ["", "## 同一事件上的变化", "",
              "资格按对话和谓词跨度配对，列出新增、撤销、保留，以及保留中角色变化和来源变化的次数。"
              "后三列只在两边都选中的标注谓词上计算纠正数和新错数，括号内为共同选中数。", "",
              _row("对照 → 实验", "角色 F1 Δ", "资格变化", "来源类别", "来源跨度", "记忆资格"), _row(*(["---"] * 6))]
    for (before, after), diff in paired.items():
        old, new = before.split("/")[0], after.split("/")[0]
        if (before not in focus or after not in focus
                or (old != new and (old, new) not in {("base", "A"), ("base", "ABCD"), ("BCD", "ABCD")})):
            continue
        grants = diff["grant_changes"]
        counts = [sum(grants[key].values()) for key in ("added", "removed")]
        counts.extend(grants[k] for k in ("kept", "roles_changed", "source_changed"))
        fields = []
        for key in ("source", "source_span", "memory_eligible"):
            change = diff["attribute_changes"][key]
            fields.append(f"{change['corrected']}/{change['regressed']} ({change['both_selected']})"
                          if change["both_selected"] else "—")
        lines.append(_row(f"{before} → {after}", _value(diff["metrics"]["role_f1"]["delta"], True),
                          "/".join(map(str, counts)), *fields))
    return "\n".join(lines) + "\n"


def _destination(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output = output.resolve()
    if any((p / ".git").exists() for p in output.parents):
        raise ValueError("choose an output directory outside Git worktrees")
    return output


def publish(report, output):
    """Stage all aggregate files together so a failed export cannot masquerade as a run."""
    output = _destination(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "results"
        stage.mkdir()
        data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        (stage / "matrix.json").write_text(data + "\n", encoding="utf-8")
        (stage / "summary.md").write_text(markdown(report), encoding="utf-8")
        if "presence" in report:
            (stage / "findings.md").write_text(default_findings(report), encoding="utf-8")
        stage.rename(output)


def _finish(report, output, verify):
    publish(report, output)
    print(f"{len(report['arms'])} arms, {len(report['comparisons'])} comparisons in {output}")
    if (not report["complete"] or not report["default_intact"] or not report.get("facade_intact", True)
            or (verify and not report["checks_passed"])):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory outside Git")
    parser.add_argument("--lane-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--pins", nargs=4, metavar=("A", "B", "C", "D"),
                        help="override all four fixed commits")
    parser.add_argument("--defaults", action="store_true",
                        help="pin local branch tips unless --pins is given and measure all 16 lane subsets")
    parser.add_argument("--ablate-a", nargs="?", const="latest", metavar="PIN",
                        help="compare the clean business baseline to A alone, optionally pinning its tip")
    parser.add_argument("--via", nargs="+", metavar="PIN",
                        help="also measure earlier A revisions in ancestry order with --ablate-a")
    parser.add_argument("--stages", action="store_true",
                        help="also disable binding and boundary refinement in the endpoint A pipeline")
    parser.add_argument("--previous-pins", nargs=4, metavar=("A", "B", "C", "D"),
                        help="replay a four-lane reference, including public APIs for two R4 cards")
    parser.add_argument("--project-decoded", action="store_true",
                        help="measure A.project_decoded on B and C using round 3 pins unless overridden")
    parser.add_argument("--round4", action="store_true",
                        help="measure the current round-4 public lane APIs and pins")
    parser.add_argument("--chain", action="store_true",
                        help="include round-4 C proposal to B binding trials with and without A projection")
    parser.add_argument("--verify", action="store_true",
                        help="run the controller test modules in each non-factorial checkout")
    parser.add_argument("--factorial", action="store_true",
                        help="cross all versions of the original and round 3 cards or the supplied pins")
    args = parser.parse_args()
    if args.ablate_a is None and (args.via or args.stages):
        parser.error("--via and --stages require --ablate-a")
    if args.ablate_a is not None and any((args.defaults, args.pins, args.previous_pins, args.project_decoded,
                                         args.round4, args.chain, args.factorial)):
        parser.error("--ablate-a measures only A, use --via for earlier A pins")
    if args.defaults and any((args.previous_pins, args.project_decoded, args.round4, args.chain, args.factorial)):
        parser.error("--defaults accepts one card only, with optional --pins and --verify")
    args.round4 = args.round4 or args.chain
    pins = ROUND4_PINS if args.round4 else PROJECT_PINS if args.project_decoded or args.factorial else PINS
    if args.pins:
        pins = dict(zip(PINS, args.pins, strict=True))
    if (args.project_decoded or (args.defaults and args.pins)) and pins["A"] == PINS["A"]:
        parser.error("the original A commit predates project_decoded")
    output = _destination(args.output)
    repo = Path(__file__).resolve().parents[1]
    head = _git(repo, "rev-parse", "--short=12", "HEAD").stdout.strip()
    if args.ablate_a is not None:
        pin = None if args.ablate_a == "latest" else args.ablate_a
        result = ablate_a(repo, head, root=args.lane_root, pin=pin, via=args.via or (),
                          stages=args.stages, verify=args.verify)
        return _finish(result, output, args.verify)
    lanes = (latest_lanes(args.lane_root) if args.defaults and not args.pins
             else accepted_lanes(args.lane_root, pins))
    previous = None
    if args.previous_pins or args.factorial:
        old = (dict(zip(PINS, args.previous_pins, strict=True)) if args.previous_pins
               else ROUND4_PINS if args.round4 else PINS)
        previous = accepted_lanes(args.lane_root, old)
    report = experiment(repo, head, lanes, project=args.project_decoded, previous=previous,
                        all_versions=args.factorial, round4=args.round4, chain=args.chain, verify=args.verify,
                        defaults=args.defaults)
    _finish(report, output, args.verify)


if __name__ == "__main__":
    main()
