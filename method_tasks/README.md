# Method Tasks

This directory contains the runnable method task implementations. Most users should start from the repository-root launcher:

```bash
python main.py --dry-run
python main.py --tasks keyitem --questionnaires bfi44 --models gpt-4o-mini
```

Task groups:

- `item_memorization/`: `semantic`, `keyitem`
- `evaluation_memorization/`: `recognition`, `option_score`
- `target_score_matching/`: `target_score_per_item`

The launcher groups requested task names and calls only the needed modules. The task modules read questionnaire files from the repository-level `data/` directory, read prompt templates from each task directory, and write run outputs to the repository-level `outputs/` directory.
