# Gemma 4 Developer Agent（Kaggle）

这是 Kaggle「Gemma 4 Developer Agent」竞赛的参赛工作。目标是让一个基于
Gemma 4 31B 的智能体，在给定代码仓库中定位并修复 bug、运行定向测试并提交补丁。
本仓库保存候选提交的配置与提示词、评测实验和本地验证工具。

## 当前状态（重要）

- 已提交的基线候选公开分数为 **0.08**，公开榜约使用一半测试数据。
- LoRA 训练仅完成 adapter 管线检查（12 个优化步），且训练数据存在泄漏，adapter 未保存，
  不能作为比赛提交候选。
- `submission-v2`、`submission-v3` 为实验候选，多数尚未完成官方配对评测。
- 以上均不构成通过率、排名或性能承诺；只有官方评测的 `resolved` 判定才能作为结论。

## 目录结构

- `submission/` — 已提交的基线候选（v1）：代理配置与系统提示词，打包见 `submission.zip`。
- `submission-v2/` — 实验候选：在提示词中加入工具调用预算分配规则（未官方评测）。
- `submission-v3/` — 实验候选：改用 `rg`/`grep` + `sed` 精读大文件，并移除 v2 的预算规则（未官方评测）。
- `repair-pilot/` — LoRA 管线检查与本地 toy fixture，结果不可作为提交候选。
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
