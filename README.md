# Gemma 4 Developer Agent（Kaggle）

面向 Kaggle「Gemma 4 Developer Agent」竞赛，围绕复杂 issue 理解、代码定位、补丁生成与验证等环节，基于 Gemma 4 31B 构建代码修复智能体。项目配置了源码读取、命令执行、文件编辑、测试验证和补丁提交工具，并迭代预算管理与大文件有界读取提示词。

项目在 FastAPI、Requests、Rich、HTTPX 的固定八题上开展了 baseline、v2 和 v3 版本评测，并搭建本地代码修复 fixtures，探索 LoRA 微调流程。当前可核对的三版结果均为 1/8。LoRA 试验尚未完成竞赛推理集成和配对评测，现有结果不能证明微调提升了代码修复能力。

本仓库保存候选提交配置与提示词、评测实验、训练试验记录和本地验证工具。

## 当前状态（重要）

- 提交清单记录基线公开分数为 **0.08**；另一份后续记录写为 **0.10**。现有材料没有 submission ID 或历史榜单快照可解释差异。
- LoRA 玩具试验运行了 12 个优化步并产生 adapter，但训练提示包含参考修复答案，不能作为有效代码修复训练结果；该 adapter 未集成到竞赛候选。后续无答案泄漏训练仅完成 1 个梯度步，未保存 adapter。
- baseline 与 v2 已完成固定八题配对评测，各解决 1 题。Kaggle Notebook 中记录的 baseline 与 v3 结果也各解决 1 题；v3 没有完整的本地逐题原始结果包。
- 以上均不构成通过率、排名或性能承诺；只有官方评测的 `resolved` 判定才能作为结论。

## 目录结构

- `submission/` — 已提交的基线候选（v1）：代理配置与系统提示词，打包见 `submission.zip`。
- `submission-v2/` — 实验候选：在提示词中加入工具调用预算分配规则，并纳入固定八题配对评测。
- `submission-v3/` — 实验候选：建议使用 `rg`/`grep` 与 `sed` 有界读取大文件；结果记录在 Kaggle Notebook 中。
- `repair-pilot/` — LoRA 初步试验与本地 toy fixture；试验存在答案泄漏，结果不可作为有效训练或竞赛成绩。
- `output/` — 工作文档、Jupyter 配对评测笔记本与本地评测产物。
- `submission-manifest.json` — 提交包校验（SHA-256）与评测记录。

## 代理配置入口

候选入口是各目录下的 `agent.yaml`，通过 `!include` 引用 `prompts/system.md` 和
`configs/sampling.yaml`：

```yaml
name: swe_baseline_agent
model: gemma-4-31b-it-qat-w4a16-ct
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
generate_content_config: !include configs/sampling.yaml
```

模型使用 `gemma-4-31b-it-qat-w4a16-ct` 基座，不加载 LoRA adapter。

## 本地自测

运行 repair-pilot 的本地 fixture 自检：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 repair-pilot/fixtures.py
```

该 fixture 包含八个训练样例和四个留出样例，均来自互不重叠的缺陷族，不使用竞赛补丁或隐藏测试。
