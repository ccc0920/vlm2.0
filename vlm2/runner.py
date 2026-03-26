import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import time

from tqdm import tqdm

from vlm2.config import load_config
from vlm2.dataset import discover_categories, load_category_samples
from vlm2.eval_utils import build_metrics, compare_prediction, extract_answer_for_eval
from vlm2.llm import ChatParams, OpenAICompatibleVLM
from vlm2.tools import ToolRuntime
from vlm2.workflow_agent import WorkflowMathAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run caption + step-planner + tool-execution inference on MathVista")
    parser.add_argument(
        "--data-root",
        type=str,
        default="/home/huyuxuan/hyx/vlm2.0/data/MathVista",
        help="MathVista root folder containing 7 category folders and images/",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="YAML config path",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="output",
        help="Output folder root",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional subset of categories, e.g. 'algebraic reasoning'",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for quick debugging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if cfg.model.backend != "local_vllm":
        raise ValueError("Only local_vllm backend is implemented in v2.0")

    vlm_model = OpenAICompatibleVLM(
        model_name=cfg.model.model_name,
        base_url=cfg.model.base_url,
        api_key=cfg.model.api_key,
    )
    vlm_params = ChatParams(
        temperature=cfg.model.temperature,
        max_new_tokens=cfg.model.max_new_tokens,
    )

    caption_model = OpenAICompatibleVLM(
        model_name=cfg.caption_model.model_name,
        base_url=cfg.caption_model.base_url,
        api_key=cfg.caption_model.api_key,
    )
    caption_params = ChatParams(
        temperature=cfg.caption_model.temperature,
        max_new_tokens=cfg.caption_model.max_new_tokens,
    )

    planner_model = OpenAICompatibleVLM(
        model_name=cfg.planner_model.model_name,
        base_url=cfg.planner_model.base_url,
        api_key=cfg.planner_model.api_key,
    )
    planner_params = ChatParams(
        temperature=cfg.planner_model.temperature,
        max_new_tokens=cfg.planner_model.max_new_tokens,
    )

    runtime = ToolRuntime(model=vlm_model, chat_params=vlm_params)
    enabled_tools = runtime.get_callable_tools(
        enable_visual_qa=cfg.tools.enable_visual_qa,
        enable_calculator=cfg.tools.enable_calculator,
        enable_text_reader=cfg.tools.enable_text_reader,
    )

    agent = WorkflowMathAgent(
        vlm_model=vlm_model,
        vlm_params=vlm_params,
        caption_model=caption_model,
        caption_params=caption_params,
        planner_model=planner_model,
        planner_params=planner_params,
        enabled_tools=enabled_tools,
        runtime=runtime,
        max_steps=cfg.agent.max_steps,
        verbose=cfg.agent.verbose,
    )

    data_root = Path(args.data_root)
    categories = args.categories or discover_categories(data_root)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / f"mathvista_caption_plan_tools_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    category_dir = run_dir / "by_category"
    category_dir.mkdir(parents=True, exist_ok=True)

    records: List[dict] = []
    detailed_results: List[dict] = []
    category_time_map = {}

    for category in categories:
        samples = load_category_samples(data_root=data_root, category=category)
        if args.max_samples is not None:
            samples = samples[: args.max_samples]

        category_start = time.perf_counter()
        category_records: List[dict] = []
        safe_category_name = category.replace(" ", "_")
        category_file = category_dir / f"{safe_category_name}.jsonl"

        with open(category_file, "w", encoding="utf-8") as category_writer:
            for sample in tqdm(samples, desc=f"Running {category}"):
                result = agent.run(task=sample.query, image_path=sample.image_path)
                prediction = result.get("final_answer", "") or ""
                extracted_answer = extract_answer_for_eval(prediction, sample.question_type)
                is_correct = compare_prediction(prediction, sample.answer, sample.question_type, sample.query)
                steps = result.get("steps", [])
                caption = result.get("caption", "")
                draft_steps = result.get("draft_steps", [])
                revised_steps = result.get("revised_steps", [])

                traj_path = traj_dir / f"{sample.sample_id}.json"
                with open(traj_path, "w", encoding="utf-8") as file:
                    json.dump(result, file, ensure_ascii=False, indent=2)

                record = {
                    "id": sample.sample_id,
                    "category": sample.category,
                    "question_type": sample.question_type,
                    "query": sample.query,
                    "image_path": sample.image_path,
                    "prediction": prediction,
                    "extracted_answer": extracted_answer,
                    "answer": sample.answer,
                    "is_correct": is_correct,
                    "trajectory_path": str(traj_path),
                }
                records.append(record)
                category_records.append(record)

                detail_record = {
                    "id": sample.sample_id,
                    "category": sample.category,
                    "question_type": sample.question_type,
                    "query": sample.query,
                    "image_path": sample.image_path,
                    "ground_truth": sample.answer,
                    "caption": caption,
                    "draft_steps": draft_steps,
                    "revised_steps": revised_steps,
                    "final_prediction": prediction,
                    "extracted_answer": extracted_answer,
                    "is_correct": is_correct,
                    "step_count": len(steps),
                    "steps": steps,
                }
                detailed_results.append(detail_record)
                category_writer.write(json.dumps(detail_record, ensure_ascii=False) + "\n")

        category_elapsed = time.perf_counter() - category_start
        category_time_map[category] = category_elapsed

        category_metrics = build_metrics(category_records)
        print(
            f"Category {category}: evaluated={category_metrics['evaluated']} "
            f"correct={category_metrics['correct']} "
            f"accuracy={category_metrics['accuracy']} "
            f"time={category_elapsed:.2f}s"
        )

    pred_file = run_dir / "predictions.jsonl"
    with open(pred_file, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    metrics = build_metrics(records)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    category_summary = {}
    for category, stat in metrics.get("by_category", {}).items():
        category_summary[category] = {
            "total": stat.get("total", 0),
            "evaluated": stat.get("evaluated", 0),
            "correct": stat.get("correct", 0),
            "accuracy": stat.get("accuracy", None),
            "inference_time_seconds": round(category_time_map.get(category, 0.0), 4),
        }

    final_json = {
        "run_info": {
            "timestamp": ts,
            "data_root": str(data_root),
            "categories": categories,
            "total_samples": len(records),
            "model_name": cfg.model.model_name,
        },
        "category_accuracy": category_summary,
        "overall_accuracy": {
            "evaluated": metrics.get("evaluated", 0),
            "correct": metrics.get("correct", 0),
            "accuracy": metrics.get("accuracy", None),
        },
        "results": detailed_results,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(final_json, file, ensure_ascii=False, indent=2)

    print("Run complete")
    print(f"Predictions: {pred_file}")
    print(f"Metrics: {run_dir / 'metrics.json'}")
    print(f"By-category JSONL folder: {category_dir}")
    print(f"Summary: {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
