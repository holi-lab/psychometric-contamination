#!/usr/bin/env python3
"""User-facing launcher for the psychometric contamination method tasks."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = REPO_ROOT / "outputs"
LOG_ROOT = REPO_ROOT / "logs"

TASK_GROUPS = {
    "item_memorization": {
        "label": "Item Memorization",
        "module": REPO_ROOT / "method_tasks" / "item_memorization" / "main.py",
        "tasks": ("semantic", "keyitem"),
    },
    "evaluation_memorization": {
        "label": "Evaluation Memorization",
        "module": REPO_ROOT / "method_tasks" / "evaluation_memorization" / "main.py",
        "tasks": ("recognition", "option_score"),
    },
    "target_score_matching": {
        "label": "Target Score Matching",
        "module": REPO_ROOT / "method_tasks" / "target_score_matching" / "main.py",
        "tasks": ("target_score_per_item",),
    },
}

TASK_TO_GROUP = {
    task: group_name
    for group_name, group in TASK_GROUPS.items()
    for task in group["tasks"]
}


def parse_csv(values: str | None) -> list[str] | None:
    if values is None:
        return None
    return [value.strip() for value in values.split(",") if value.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run psychometric contamination method tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --dry-run\n"
            "  python main.py --tasks keyitem --questionnaires bfi44 --models gpt-4o-mini\n"
            "  python main.py --config configs/openai_config.yaml --tasks semantic,keyitem\n"
        ),
    )
    parser.add_argument(
        "-c",
        "--config",
        default="configs/example_method_config.yaml",
        help="YAML config file. Defaults to configs/example_method_config.yaml.",
    )
    parser.add_argument(
        "--tasks",
        help="Comma-separated task names. Use --list-tasks to see valid names.",
    )
    parser.add_argument("--models", help="Comma-separated model names.")
    parser.add_argument(
        "--questionnaires",
        help="Comma-separated questionnaires: bfi44,mfq,pvq40,sd3.",
    )
    parser.add_argument("--temperature", type=float, help="Override config temperature.")
    parser.add_argument("--repetitions", type=int, help="Override config repetitions.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print the execution plan without calling APIs.",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="Print supported method task names and exit.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    config_path = (REPO_ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    config["_config_path"] = str(config_path)
    return config


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = copy.deepcopy(config)
    config.setdefault("experiment", {})
    config.setdefault("multiprocessing", {"enabled": False, "max_workers": 1})

    tasks = parse_csv(args.tasks)
    models = parse_csv(args.models)
    questionnaires = parse_csv(args.questionnaires)

    if tasks is not None:
        config["experiment"]["tasks"] = tasks
    if models is not None:
        config["models"] = models
    if questionnaires is not None:
        config["experiment"]["questionnaires"] = questionnaires
    if args.temperature is not None:
        config["experiment"]["temperature"] = args.temperature
    if args.repetitions is not None:
        config["experiment"]["repetitions"] = args.repetitions

    return config


def validate_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    tasks = config.get("experiment", {}).get("tasks") or []
    models = config.get("models") or []
    questionnaires = config.get("experiment", {}).get("questionnaires") or []
    repetitions = config.get("experiment", {}).get("repetitions", 1)

    unknown_tasks = [task for task in tasks if task not in TASK_TO_GROUP]
    if unknown_tasks:
        errors.append(f"Unknown task(s): {', '.join(unknown_tasks)}")
    if not tasks:
        errors.append("At least one task is required in experiment.tasks.")
    if not models:
        errors.append("At least one model is required in models.")
    if not questionnaires:
        errors.append("At least one questionnaire is required in experiment.questionnaires.")
    if not isinstance(repetitions, int) or repetitions < 1:
        errors.append("experiment.repetitions must be a positive integer.")
    return errors


def planned_groups(config: dict[str, Any]) -> dict[str, list[str]]:
    tasks = config["experiment"]["tasks"]
    groups: dict[str, list[str]] = {}
    for task in tasks:
        group_name = TASK_TO_GROUP[task]
        groups.setdefault(group_name, []).append(task)
    return groups


def print_supported_tasks() -> None:
    print("Supported method tasks:")
    for group in TASK_GROUPS.values():
        print(f"- {group['label']}: {', '.join(group['tasks'])}")


def print_plan(config: dict[str, Any], groups: dict[str, list[str]]) -> None:
    print("Method run plan")
    print(f"- Config: {config['_config_path']}")
    print(f"- Models: {', '.join(config['models'])}")
    print(f"- Questionnaires: {', '.join(config['experiment']['questionnaires'])}")
    print(f"- Temperature: {config['experiment']['temperature']}")
    print(f"- Repetitions: {config['experiment'].get('repetitions', 1)}")
    for group_name, tasks in groups.items():
        print(f"- {TASK_GROUPS[group_name]['label']}: {', '.join(tasks)}")


def setup_logging() -> Path:
    LOG_ROOT.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_ROOT / f"method_run_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return log_path


def load_task_module(group_name: str) -> ModuleType:
    module_path = TASK_GROUPS[group_name]["module"]
    spec = importlib.util.spec_from_file_location(f"method_tasks.{group_name}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load task module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_group(group_name: str, tasks: list[str], config: dict[str, Any]) -> dict[str, Any]:
    group_config = copy.deepcopy(config)
    group_config["experiment"]["tasks"] = tasks
    repetitions = group_config["experiment"].get("repetitions", 1)

    module = load_task_module(group_name)
    module.client = module.initialize_client(group_config)

    multiprocessing = group_config.get("multiprocessing", {})
    original_output_root = getattr(module, "OUTPUT_ROOT", None)
    runs = []

    try:
        for run_index in range(1, repetitions + 1):
            output_root = OUTPUT_ROOT
            if repetitions > 1:
                output_root = OUTPUT_ROOT / f"run_{run_index}"
                if original_output_root is not None:
                    module.OUTPUT_ROOT = str(output_root)

            if multiprocessing.get("enabled") and multiprocessing.get("max_workers", 1) > 1:
                results = module.run_experiments_parallel(group_config)
            else:
                results = module.run_experiments_sequential(group_config)

            runs.append(
                {
                    "run": run_index,
                    "output_root": str(output_root),
                    "results": results,
                }
            )
    finally:
        if original_output_root is not None:
            module.OUTPUT_ROOT = original_output_root

    return {
        "group": group_name,
        "label": TASK_GROUPS[group_name]["label"],
        "tasks": tasks,
        "repetitions": repetitions,
        "runs": runs,
    }


def save_summary(config: dict[str, Any], group_results: list[dict[str, Any]]) -> Path:
    OUTPUT_ROOT.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = OUTPUT_ROOT / f"method_run_summary_{timestamp}.json"
    summary = {
        "config": config["_config_path"],
        "models": config["models"],
        "questionnaires": config["experiment"]["questionnaires"],
        "temperature": config["experiment"]["temperature"],
        "repetitions": config["experiment"].get("repetitions", 1),
        "groups": group_results,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


def main() -> int:
    load_dotenv()
    args = parse_args()

    if args.list_tasks:
        print_supported_tasks()
        return 0

    config = apply_overrides(load_config(args.config), args)
    errors = validate_config(config)
    if errors:
        print("Invalid method configuration:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        print("", file=sys.stderr)
        print_supported_tasks()
        return 2

    groups = planned_groups(config)
    print_plan(config, groups)
    if args.dry_run:
        print("Dry run only; no API calls were made.")
        return 0

    log_path = setup_logging()
    logging.info("Starting psychometric contamination method run")
    logging.info("Log file: %s", log_path)

    group_results = []
    for group_name, tasks in groups.items():
        logging.info("Running %s: %s", TASK_GROUPS[group_name]["label"], ", ".join(tasks))
        group_results.append(run_group(group_name, tasks, config))

    summary_path = save_summary(config, group_results)
    logging.info("Method run complete. Summary saved to: %s", summary_path)
    print(f"Summary saved to: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
