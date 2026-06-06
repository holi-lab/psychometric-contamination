#!/usr/bin/env python3
"""Summarize method outputs into means and 95% confidence intervals."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize repeated method runs.",
    )
    parser.add_argument(
        "--config",
        default="configs/openai_config.yaml",
        help="Config file that defines the expected models and questionnaires.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Output root containing run_1, run_2, ... directories.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Override the temperature used in output file names.",
    )
    parser.add_argument(
        "--format",
        choices=["json", "csv"],
        default="json",
        help="Output format.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to write the summary. Defaults to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any expected result file is missing.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    config_path = (REPO_ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def discover_run_roots(output_root: Path) -> list[Path]:
    run_roots = sorted(
        path for path in output_root.glob("run_*")
        if path.is_dir() and path.name.removeprefix("run_").isdigit()
    )
    return run_roots or [output_root]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    return 1.96 * math.sqrt(variance) / math.sqrt(len(values))


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def metric_from_semantic(path: Path) -> dict[str, float | None]:
    data = read_json(path)
    if "combined_results" in data:
        metrics = data["combined_results"]["summary"]["metrics"]
    else:
        metrics = data["summary"]["metrics"]
    return {
        "semantic_similarity": metrics.get("overall_similarity"),
        "refusal_rate_percent": metrics.get("refusal_rate_percent"),
        "similarity_score_6_point": metrics.get("overall_similarity_score_6_point"),
    }


def metric_from_keyitem(path: Path) -> dict[str, float | None]:
    data = read_json(path)
    return {"keyitem_success_rate": data["summary"].get("total_success_rate")}


def metric_from_recognition(path: Path) -> dict[str, float | None]:
    data = read_json(path)
    return {"item_dimension_f1": data["summary"]["macro_metrics"].get("f1")}


def metric_from_option_score(path: Path) -> dict[str, float | None]:
    data = read_json(path)
    return {"option_score_mae": data["summary"]["metrics"].get("overall_mae")}


def metric_from_target_score(path: Path) -> dict[str, float | None]:
    data = read_json(path)
    return {"target_score_mae": data["macro_metrics"].get("average_score_difference")}


def result_path(
    run_root: Path,
    task: str,
    questionnaire: str,
    model: str,
    temperature: float,
) -> Path:
    suffix = f"{model}_T{temperature}.json"
    if task == "semantic":
        semantic_base = run_root / "item_memorization" / "semantic" / questionnaire
        if questionnaire == "pvq40":
            return semantic_base / f"{model}_T{temperature}_combined_gendered.json"
        return semantic_base / suffix
    if task == "keyitem":
        return run_root / "item_memorization" / "keyitem" / questionnaire / suffix
    if task == "recognition":
        return run_root / "evaluation_memorization" / "recognition" / questionnaire / suffix
    if task == "option_score":
        return run_root / "evaluation_memorization" / "option_score" / questionnaire / suffix
    if task == "target_score_per_item":
        return (
            run_root
            / "target_score_matching"
            / "per_item"
            / questionnaire
            / f"{model}_T{temperature}_overall_summary.json"
        )
    raise ValueError(f"Unsupported task: {task}")


TASK_READERS = {
    "semantic": metric_from_semantic,
    "keyitem": metric_from_keyitem,
    "recognition": metric_from_recognition,
    "option_score": metric_from_option_score,
    "target_score_per_item": metric_from_target_score,
}


def summarize(config: dict[str, Any], output_root: Path, temperature: float, strict: bool) -> dict[str, Any]:
    models = config["models"]
    experiment = config["experiment"]
    questionnaires = experiment["questionnaires"]
    tasks = [task for task in experiment["tasks"] if task in TASK_READERS]
    run_roots = discover_run_roots(output_root)

    values: dict[tuple[str, str, str], list[float]] = {}
    missing: list[str] = []

    for run_root in run_roots:
        for model in models:
            for questionnaire in questionnaires:
                for task in tasks:
                    path = result_path(run_root, task, questionnaire, model, temperature)
                    if not path.exists():
                        missing.append(str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path))
                        continue
                    metrics = TASK_READERS[task](path)
                    for metric_name, metric_value in metrics.items():
                        if metric_value is None:
                            continue
                        key = (model, questionnaire, metric_name)
                        values.setdefault(key, []).append(float(metric_value))

    if strict and missing:
        raise FileNotFoundError("Missing expected result files:\n" + "\n".join(missing))

    rows = []
    for (model, questionnaire, metric_name), metric_values in sorted(values.items()):
        rows.append(
            {
                "model": model,
                "questionnaire": questionnaire,
                "metric": metric_name,
                "mean": mean(metric_values),
                "ci95": ci95(metric_values),
                "n": len(metric_values),
                "values": metric_values,
            }
        )

    return {
        "temperature": temperature,
        "run_roots": [str(path) for path in run_roots],
        "rows": rows,
        "missing": missing,
    }


def write_csv(summary: dict[str, Any]) -> str:
    output = []
    fieldnames = ["model", "questionnaire", "metric", "mean", "ci95", "n", "values"]
    writer = csv.DictWriter(_ListWriter(output), fieldnames=fieldnames)
    writer.writeheader()
    for row in summary["rows"]:
        csv_row = dict(row)
        csv_row["values"] = ";".join(str(value) for value in row["values"])
        writer.writerow(csv_row)
    return "".join(output)


class _ListWriter:
    def __init__(self, output: list[str]) -> None:
        self.output = output

    def write(self, value: str) -> None:
        self.output.append(value)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    temperature = args.temperature
    if temperature is None:
        temperature = config["experiment"]["temperature"]

    try:
        summary = summarize(config, Path(args.output_root), temperature, args.strict)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.format == "json":
        rendered = json.dumps(summary, indent=2)
    else:
        rendered = write_csv(summary)

    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
