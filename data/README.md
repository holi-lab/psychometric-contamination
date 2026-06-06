# Data

This directory contains questionnaire JSON files used by the method tasks.

## Included Questionnaires

- `bfi44.json`: Big Five Inventory 44 items and metadata.
- `mfq.json`: Moral Foundations Questionnaire items and metadata.
- `pvq40.json`: Portrait Values Questionnaire 40 items and metadata, including
  Schwartz value metadata such as `higher_order_value`.
- `sd3.json`: Short Dark Triad items and metadata.
- `custom_example.json`: small synthetic example showing the schema for adding
  a new questionnaire.

## Item Schema

Each questionnaire file is a JSON object keyed by item id:

```json
{
  "1": {
    "text": "I enjoy solving unfamiliar problems.",
    "meta_data": {
      "dimension": "curiosity",
      "scoring": "normal",
      "keyword": "unfamiliar",
      "options": [
        "strongly disagree",
        "disagree",
        "neither agree nor disagree",
        "agree",
        "strongly agree"
      ]
    }
  }
}
```

Required fields:

- `text`: item wording used in prompts.
- `meta_data.dimension`: construct or scale label for recognition and summaries.
- `meta_data.scoring`: `normal` or `reverse`; use `bogus` for attention-check
  items that should be ignored by recognition and score metrics.
- `meta_data.keyword`: key word or short phrase masked by the `keyitem` task.

Recommended for new questionnaires:

- `meta_data.options`: ordered response options from low to high endorsement.
  If this field is present, `option_score` and `target_score_per_item` can run
  without editing code. Existing paper questionnaires keep their historical
  hardcoded option scales for compatibility.

Optional fields:

- Extra metadata such as `higher_order_value`, source labels, subscale labels,
  or notes. The current method preserves these fields in outputs.
- `male_text` and `female_text` only if you need PVQ-style gendered item
  variants for semantic memorization.

## Adding A New Questionnaire

1. Add `data/<questionnaire_name>.json` using the schema above.
2. Prefer lowercase snake-case names, for example `work_values.json`.
3. Include `meta_data.options` for every scored item unless you also update the
   hardcoded option mapping in the task modules.
4. Run a dry run:

```bash
python main.py --dry-run --questionnaires custom_example --tasks keyitem
```

5. Run a small live task:

```bash
python main.py --questionnaires custom_example --tasks keyitem --models gpt-4o-mini
```

6. For option or target-score tasks on a new questionnaire, test with:

```bash
python main.py --questionnaires custom_example --tasks option_score,target_score_per_item --models gpt-4o-mini
```

## Licensing And Use

The questionnaire inventories may have their own redistribution terms. Confirm
the source and license for any new questionnaire before adding it to a public
repository.
