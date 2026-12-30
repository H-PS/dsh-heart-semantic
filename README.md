# HEART R73 语义候选流水线脱敏迭代快照

本仓库为脱敏后的核心代码与测试快照，供内部代码审查与任务拆分使用（**公开脱敏仓库**）。

## 脱敏范围（为保证安全与盲测有效性已剔除）
- **不含任何历史 Git 提交记录**（干净单初始提交，避免历史夹带敏感配置）；
- 已剔除第三方受限源码目录 `source/`、历史评测与盲测预测报告目录 `reports/`、内部交接/任务书文档与清单文件；
- 已剔除 **封存盲测集 `HOLDOUT` 数据与标签**（保护盲测集不被公开污染；含 `s90_integrated/test_baselines.py` 或 `test_eval.py` 中依赖封存字节哈希校验的用例需在完整内部环境运行）；
- 已剔除凭据配置文件，并对源码做凭据样式扫描（Key/Token/私钥/JWT 命中数为 0）。

## 版本内容
- 基于业务基线 `3ee84e8` 合并多路语义迭代的代码成果：
  - 候选语义主入口：`s90_lanes/integration/api.py`（`analyze_dialogue`，对应路由 `s90-engine`）；
  - 谓词候选与边界：`pred89/`、`s90_lanes/predicate/`；
  - 论元与联合判别：`joint89/`、`s90_lanes/argument/`、`s90_lanes/joint/`；
  - 链接、提及与联合解码：`link87/`、`mention88/`、`joint88/`；
  - 跨分支隔离试合并与对照评测工具：`sem_eval_lab/`。

## 本地测试运行方式
要求 Python 3.11（Linux 原生 LF 检出最佳，推荐 `core.autocrlf=false`）：
```bash
python3 -B -m unittest -q s90_integrated.test_contract s90_integrated.test_baselines joint89.test_joint89 joint88.test_joint88
```

## 当前验证结论（截至本快照）
- 合并后 102 个相关测试模块（1209 个用例）在 Linux LF 环境全部通过；
- 盲测提示：候选 `s90-engine` 在调试集 dev 上角色 F1 达 0.869，但在盲测 HOLDOUT 上角色 F1 0.1815 低于基线 B 的 0.2105（过拟合精确率下降，详见内部盲测记录，盲测标签本身未上传）；**因此默认路由保持基线 B 未切换**（`allow_external_ready=false`）。

## 公开版额外脱敏说明
- 为防盲测/评测标签泄露，`s90_lanes/eval/data/`（train/dev/CAL）保留了输入句子 `turns` 供句式与接口结构参考，但**已移除所有 `gold` 标准答案标签字段**；封存盲测集 `HOLDOUT` 目录、第三方 `source/` 原始包、历史 `reports/` 报告及含 gold 的 fixtures 均未包含；
- 本地跑纯契约/单元测试（不依赖 gold 标签的模块）可直接 `python3 -B -m unittest`；依赖 gold 标签或封存基线字节校验的测试需在完整内部环境运行。

## License / 许可证

The original software source code and original software documentation in this public snapshot for which H-PS holds the rights are licensed under the [MIT License](LICENSE). This grant does not extend to third-party code or material, imported baseline `baselines/s89_b/` (see its `VENDOR.md` and `PROVENANCE.json`), datasets, dialogue corpora, evaluation fixtures/labels, model weights/artifacts, or other material with separate or unverified provenance. Those materials remain subject to their own rights and licenses; no additional redistribution rights are granted by this repository. The private HEART repository and omitted materials are not included in this grant.

MIT 许可证仅适用于 H-PS 有权授权的本公开快照原创软件代码及其原创软件文档。第三方材料、导入基线、数据与评测夹具、模型权重及其他来源未核实的材料不在此次授权范围；保留其原有权利和许可。私有 HEART 主仓库及未上传内容不属于本次授权。
