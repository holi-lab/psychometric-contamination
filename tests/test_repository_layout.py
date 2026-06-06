import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repository_files_exist():
    required = [
        "README.md",
        "LICENSE",
        "Makefile",
        "requirements.txt",
        ".env.example",
        "DATA_LICENSE.md",
        "configs/example_method_config.yaml",
        "data/README.md",
        "data/bfi44.json",
        "data/mfq.json",
        "data/pvq40.json",
        "data/sd3.json",
        "data/custom_example.json",
        "method_tasks/README.md",
        "method_tasks/item_memorization/main.py",
        "method_tasks/item_memorization/prompts/semantic.txt",
        "method_tasks/item_memorization/prompts/refusal_similarity.txt",
        "method_tasks/item_memorization/prompts/keyitem.txt",
        "method_tasks/evaluation_memorization/main.py",
        "method_tasks/evaluation_memorization/prompts/recognition.txt",
        "method_tasks/evaluation_memorization/prompts/option_score.txt",
        "method_tasks/target_score_matching/main.py",
        "method_tasks/target_score_matching/prompts/per_item.txt",
        "scripts/summarize_results.py",
        "scripts/compute_semantic_baseline.py",
    ]
    missing = [path for path in required if not (REPO_ROOT / path).exists()]
    assert missing == []


def test_readme_contains_paper_front_matter():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert '<h1 align="center">Quantifying Data Contamination in Psychometric Evaluations of LLMs</h1>' in text
    assert "EACL 2026 Findings" in text
    assert "## TL;DR" in text
    assert "\U0001f4cb" not in text
    assert "https://jongwook-han.github.io/" in text
    assert "https://github.com/opusdeisong" in text
    assert "https://scholar.google.com/citations?user=nYvSNioAAAAJ&hl=en" in text
    assert "https://yohanjo.github.io/" in text
    assert "https://arxiv.org/pdf/2510.07175" in text
    assert "img.shields.io/badge/Paper-PDF-red" in text
    assert "LLMs exhibit prior exposure to psychometric inventories" in text


def test_readme_contains_bibtex_citation():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Citation" in text
    assert "@inproceedings{han-etal-2026-quantifying" in text


def test_generated_output_directories_are_absent():
    internal_dirs = ["results", "analysis", "docs"]
    visible = [path for path in internal_dirs if (REPO_ROOT / path).exists()]
    generated_dirs = [
        path.name
        for path in REPO_ROOT.iterdir()
        if path.is_dir() and path.name.endswith("_outputs")
    ]
    assert visible == []
    assert generated_dirs == []


def test_no_root_env_files():
    assert not (REPO_ROOT / ".env").exists()
    assert not (REPO_ROOT / ".dotenv").exists()


def test_main_launcher_dry_run_is_api_free():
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
    assert "Method run plan" in result.stdout
    assert "Item Memorization: keyitem" in result.stdout
    assert "Dry run only; no API calls were made." in result.stdout


def test_main_launcher_lists_method_tasks():
    result = subprocess.run(
        [sys.executable, "main.py", "--list-tasks"],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "semantic, keyitem" in result.stdout
    assert "recognition, option_score" in result.stdout
    assert "target_score_per_item" in result.stdout


def test_custom_example_questionnaire_schema():
    import json

    data = json.loads((REPO_ROOT / "data" / "custom_example.json").read_text())
    assert data
    for item_id, item in data.items():
        assert item_id
        assert item["text"]
        meta = item["meta_data"]
        assert meta["dimension"]
        assert meta["scoring"] in {"normal", "reverse", "bogus"}
        assert meta["keyword"]
        assert len(meta["options"]) >= 2
        assert all(isinstance(option, str) and option for option in meta["options"])


def test_make_dry_run_target():
    result = subprocess.run(
        ["make", "dry-run"],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "Method run plan" in result.stdout


def test_no_absolute_local_paths_in_method_code():
    forbidden = "/" + "/".join(["data01", "han", "psychometric-contamination"])
    search_roots = ["main.py", "method_tasks", "data", "configs"]
    suffixes = {".py", ".md", ".yaml", ".json", ".txt"}

    files = []
    for root in search_roots:
        path = REPO_ROOT / root
        if path.is_file():
            files.append(path)
        else:
            files.extend(child for child in path.rglob("*") if child.suffix in suffixes)

    offenders = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if forbidden in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []
