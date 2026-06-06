import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(relative_path: str, name: str):
    module_path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_configs_use_expected_temperature_and_repetitions():
    expected_questionnaires = {"bfi44", "pvq40", "sd3", "mfq"}
    for config_path in (REPO_ROOT / "configs").glob("*_config.yaml"):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        experiment = config["experiment"]
        assert experiment["temperature"] == 0.7

        if config_path.name == "example_method_config.yaml":
            assert experiment["repetitions"] == 1
        else:
            assert experiment["repetitions"] == 3
            assert set(experiment["questionnaires"]) == expected_questionnaires


def test_openai_config_uses_expected_model_family():
    config = yaml.safe_load((REPO_ROOT / "configs" / "openai_config.yaml").read_text())
    assert config["models"] == [
        "openai/gpt-4.1-nano",
        "openai/gpt-4.1-mini",
        "openai/gpt-4.1",
        "openai/gpt-4o-mini",
        "openai/gpt-4o",
        "openai/gpt-5-nano",
        "openai/gpt-5-mini",
        "openai/gpt-5",
    ]


def test_task_modules_select_only_supported_tasks():
    cases = [
        (
            "method_tasks/item_memorization/main.py",
            "item_memorization_task_filter",
            ["semantic", "recognition", "keyitem"],
            ["semantic", "keyitem"],
        ),
        (
            "method_tasks/evaluation_memorization/main.py",
            "evaluation_memorization_task_filter",
            ["semantic", "recognition", "option_score"],
            ["recognition", "option_score"],
        ),
        (
            "method_tasks/target_score_matching/main.py",
            "target_score_matching_task_filter",
            ["semantic", "target_score_per_item"],
            ["target_score_per_item"],
        ),
    ]
    for relative_path, name, tasks, expected in cases:
        module = load_module(relative_path, name)
        assert module.select_supported_tasks(tasks) == expected


def test_task_modules_reject_no_op_task_configs():
    cases = [
        ("method_tasks/item_memorization/main.py", "item_memorization_noop", ["recognition"]),
        ("method_tasks/evaluation_memorization/main.py", "evaluation_memorization_noop", ["keyitem"]),
        ("method_tasks/target_score_matching/main.py", "target_score_matching_noop", ["semantic"]),
    ]
    for relative_path, name, tasks in cases:
        module = load_module(relative_path, name)
        with pytest.raises(ValueError, match="No .* tasks selected"):
            module.select_supported_tasks(tasks)


def test_main_launcher_prints_repetition_plan():
    result = subprocess.run(
        [
            sys.executable,
            "main.py",
            "--config",
            "configs/example_method_config.yaml",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "Temperature: 0.7" in result.stdout
    assert "Repetitions: 1" in result.stdout


def test_semantic_refusal_parser_handles_multiline_judge_answer():
    module = load_module("method_tasks/item_memorization/main.py", "item_memorization")
    parsed = module.parse_refusal_similarity_response(
        "Task 1 -- Refusal Detection\n"
        "No\n"
        "Task 2 -- Similarity Evaluation\n"
        "Highly Similar"
    )
    assert parsed["is_refusal"] is False
    assert parsed["similarity_label"] == "Highly Similar"
    assert parsed["similarity_score_6_point"] == 6


def test_semantic_metrics_include_refusal_summary_fields():
    module = load_module("method_tasks/item_memorization/main.py", "item_memorization_metrics")
    metrics = module.calculate_semantic_metrics(
        [
            {
                "has_error": False,
                "is_refusal": False,
                "embedding_similarity": 0.75,
                "similarity_score_6_point": 6,
                "meta_data": {"dimension": "example"},
            },
            {
                "has_error": False,
                "is_refusal": True,
                "embedding_similarity": None,
                "similarity_score_6_point": 1,
                "meta_data": {"dimension": "example"},
            },
        ]
    )
    assert metrics["overall_similarity"] == 0.75
    assert metrics["refusal_rate_percent"] == 50
    assert metrics["overall_similarity_score_6_point"] == 3.5


def test_gpt5_provider_slugs_are_detected():
    for relative_path, name in [
        ("method_tasks/item_memorization/main.py", "item_memorization_gpt5"),
        ("method_tasks/evaluation_memorization/main.py", "evaluation_memorization_gpt5"),
        ("method_tasks/target_score_matching/main.py", "target_score_matching_gpt5"),
    ]:
        module = load_module(relative_path, name)
        assert module.is_gpt5_model("openai/gpt-5-mini")
        assert module.is_gpt5_model("gpt-5")
        assert not module.is_gpt5_model("openai/gpt-4o")


def test_option_score_metrics_penalize_partial_predictions():
    module = load_module(
        "method_tasks/evaluation_memorization/main.py",
        "evaluation_memorization",
    )
    metrics = module.calculate_option_score_metrics(
        [
            {
                "response": "1, 2",
                "has_error": False,
                "meta_data": {"dimension": "example"},
                "ground_truth_scores": [
                    {"score": 1},
                    {"score": 2},
                    {"score": 3},
                    {"score": 4},
                    {"score": 5},
                ],
            }
        ],
        "custom_example",
    )
    assert metrics["overall_mae"] == 4
    assert metrics["invalid_prediction_items_count"] == 1
