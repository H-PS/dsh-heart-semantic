# HEART S89 / Astra — 本地联合事件理解

交付状态：**研究版，默认 B，不接入生产**。84 段合成留出对话中 B 候选召回 92.55%，全角色精确 F1 0.6105，未达 0.80。无真实泛化结论。复现命令从仓库根目录执行，使用 Python 3.11.2。原根目录 README、烟测、S87 和 S88 入口及哈希完全保留。

## 快速使用：仅标准库

```bash
printf '%s\n' '{"turns":[{"speaker":"A","text":"🎈小池买了花瓶。"},{"speaker":"B","text":"她后来又摔坏了。"}]}' | python3 -B -m s89.infer
python3 -B -m s89.infer --route A --input fixtures/input.jsonl
python3 -B -m s89.train --out runs/models
python3 -B -m s89.infer --route B --model runs/models/B.json --input fixtures/input.jsonl
```

默认 `s89/selected.txt` 选 B，权重 `s89/models/B.json`。可选 `--output` 写新文件（不能覆盖）；无 `--input` 时读标准输入。单行单段，输出所有轮，不需 `base`。训练固定只取 `s89/synthetic.py`，不访问开发、烟测或留出。不要把 `s89/results` 作为新实验的写目录。

## 验证与复现

```bash
sha256sum --check SHA256SUMS.txt
python3 -B smoke.py && python3 -B smoke88.py
python3 -B -m s89.audit
python3 -B -m s89.data
python3 -B -m unittest discover -v
python3 -B -m s89.bench --split dev --out runs/dev
python3 -B -m s89.bench --split holdout --out runs/holdout --repeat 5
python3 -B -m s89.bench --split holdout --out s89/results --verify
python3 -B -m s89.diagnose
```

`bench` 在 Linux 运行，需可用 `sched_setaffinity` 和 `/proc/self/status`，自动用一个可用逻辑核、固定线程数和哈希种子。默认读取已提交的三份权重。`--verify` 只重新计算分数与 oracle 诊断，不要求耗时相同。`diagnose` 使用已存预测，不更新任何参数。

如需**连旧组一起重训**，另需 NumPy、scikit-learn 及其依赖。`bash s89/reproduce.sh` 依次校验旧资产、烟测、查重、测试、训练、逐字节核对模型、用相同权重复评开发和留出、对比所有预测及复算快照。会在 `runs/` 生成独立目录，不覆盖冻结文件。若仅训练，运行 `python3 -B -m s89.train --legacy --out runs/models`。跨平台浮点、BLAS 和依赖版本可能影响旧组，脚本在模型不同时直接报错，不冒用新成绩。可选 `python3 -B -m s89.validate` 用 jsonschema 校验两条路线的全部合成输入输出和引用。实测环境：Python 3.11.2、NumPy 2.4.6、scikit-learn 1.9.1，独立契约校验用 jsonschema 4.26.0。纯推理和现成权重打分不依赖这三个包。

## 文件与来源

- `docs/audit.md` 是原始基线审计；`docs/protocol.md` 为评测前写定的标注和选优协议；`docs/design.md` 说明搜索、学习与因果状态。
- `docs/report.md` 是分组、分域、消融、性能和失败分析；`s89/results/scores.json` 保存全量指标，七份 JSONL 保存对应末轮候选和预测。
- `docs/interface.md` 和 `s89/contract.json` 定义 Core、Emotion、Attention、Life 的消费契约。`memory_eligible` 只表示候选，禁止直接写入本人长期记忆。
- 训练生成器、手写开发与合成留出、词表均为本轮原创虚构材料，可随本交付分享；不含私人语料、外部模型或下载权重。旧源码和烟测沿用原包的来源与授权边界（`SOURCE_PROVENANCE.json`），不替原作者授予第三方再许可。依赖另行安装，不随仓库分发；Python 使用 PSF 许可，本机 NumPy 元数据列出 BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0，scikit-learn 为 BSD-3-Clause，jsonschema 为 MIT，具体以各自安装包及传递依赖的许可文件为准。运行和训练均无外部生成式请求。

## 回滚和审计

原基线 `e22a527bdde305fa910c8e5ca41d11395686b5b3`，烟测审计 `00d0dd1`，预登记 `bf0c28b`，A `ec81bdb`，B 及重训 `6099534`，评测前冻结 `c0d59e9`，留出封存 `f526309`，选型与结果 `82d7cb7`，契约与分析 `4a3b785`。`git log --oneline` 查看交付末次提交；中文进度另见 `/workspace/PROGRESS.md`。

只切换 A 可用 `--route A`。如需完整还原基线且不影响当前树，用 `git worktree add --detach ../heart-s88-rollback e22a527`。用 `git diff --binary e22a527 HEAD -- .gitignore s89 docs > ../heart-s89.patch` 可导出本版本独立补丁。原版脚本始终可以在当前树直接运行。
