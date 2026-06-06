.PHONY: dry-run list-tasks summarize-openai test

dry-run:
	python main.py --dry-run

list-tasks:
	python main.py --list-tasks

summarize-openai:
	python scripts/summarize_results.py --config configs/openai_config.yaml --format csv

test:
	PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
