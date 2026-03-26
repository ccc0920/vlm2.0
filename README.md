# vlm2.0

面向 **多模态数学推理** 的轻量项目，继承 `vlm1.0` 的实现细节，并扩展为三阶段 workflow：

1. `image -> image caption agent -> caption`
2. `text + image -> vlm -> draft list of steps (thought + code)`
3. `text + caption + draft steps -> llm planner -> revised list of steps`
4. 执行 revised steps 中的 `code`，通过工具调用完成推理，最终 `final_answer` 收敛

本版本专注：**在 MathVista 七类题目上测试 caption + planner 对 step+tool 推理准确率的提升**。

## 1. 数据要求
默认数据根目录：
`/home/huyuxuan/hyx/vlm2.0/data/MathVista`

需要包含：
- 7 个类别目录（每个目录有 `data.jsonl`）
- `images/` 目录

## 2. 安装
```bash
cd /home/huyuxuan/hyx/vlm2.0
pip install -r requirements.txt
```

## 3. 模型服务（本地 vLLM，不走云 API）
项目通过 OpenAI-compatible 接口调用本地推理服务（例如 vLLM）。
你可以为三个角色分别配置模型：

- `model`：主 VLM（生成 draft steps）
- `caption_model`：图像 caption agent
- `planner_model`：文本 planner LLM（修订 steps）

先启动 vLLM（已提供脚本，参考你给的部署参数）：
```bash
bash scripts/start_vllm.sh
```

默认配置见 `configs/config.yaml`：
```yaml
model:
  backend: local_vllm
  model_name: qwen3-vl-8b-instruct
  base_url: http://127.0.0.1:8000/v1

caption_model:
  model_name: qwen3-vl-8b-instruct
  base_url: http://127.0.0.1:8000/v1

planner_model:
  model_name: qwen3-vl-8b-instruct
  base_url: http://127.0.0.1:8000/v1
```

## 4. 运行
```bash
python main.py \
  --data-root /home/huyuxuan/hyx/vlm2.0/data/MathVista \
  --config configs/config.yaml \
  --output-root output
```

可选：
- `--categories "algebraic reasoning" "geometry reasoning"`
- `--max-samples 100`（快速调试）

## 5. 输出
运行结果目录：`output/mathvista_caption_plan_tools_YYYYmmdd_HHMMSS/`
- `predictions.jsonl`：逐题预测
- `metrics.json`：整体与分类型统计
- `by_category/*.jsonl`：每个类别一个 jsonl，逐题包含：
  - `caption`
  - `draft_steps`
  - `revised_steps`
  - `steps`（执行轨迹，仅 `thought`/`code`/`observation`）
  - `extracted_answer`
- `summary.json`：汇总报告（每个类别准确率 + 推理时间 + 总体准确率）
- `trajectories/*.json`：每题完整轨迹（caption / draft_steps / revised_steps / steps / final_answer）

> 说明：如果数据中的 `answer` 为空（你当前数据大部分为空），`metrics.json` 会只统计样本数，不会得到可用 accuracy。

## 6. 核心代码
- `vlm2/workflow_agent.py`：caption + draft steps + planner revised steps + 代码执行
- `vlm2/react_agent.py`：保留 `vlm1.0` 的原始 ReAct 实现（兼容参考）
- `vlm2/tools.py`：工具定义与注册
- `vlm2/runner.py`：批处理推理与结果保存
- `vlm2/dataset.py`：MathVista 七类数据读取
