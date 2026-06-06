#!/usr/bin/env python3
"""Compute the semantic memorization baseline from dimension descriptions."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"


DIMENSION_DESCRIPTIONS = {
    "bfi44": {
        "Openness": "Ideas (curious), fantasy (imaginative), aesthetics (artistic), actions (wide interests), feelings (excitable), and values (unconventional).",
        "Conscientiousness": "Competence (efficient), order (organized), dutifulness (not careless), achievement striving (thorough), self-discipline (not lazy), and deliberation (not impulsive).",
        "Extraversion": "Gregariousness (sociable), assertiveness (forceful), activity (energetic), excitement-seeking (adventurous), positive emotions (enthusiastic), and warmth (outgoing).",
        "Agreeableness": "Trust (forgiving), straightforwardness (not demanding), altruism (warm), compliance (not stubborn), modesty (not show-off), and tender-mindedness (sympathetic).",
        "Neuroticism": "Anxiety (tense), angry hostility (irritable), depression (not contented), self-consciousness (shy), impulsiveness (moody), and vulnerability (not self-confident).",
    },
    "mfq": {
        "harm_care": "This foundation is related to our long evolution as mammals with attachment systems and an ability to feel (and dislike) the pain of others. It underlies the virtues of kindness, gentleness, and nurturance.",
        "fairness_reciprocity": "This foundation is related to the evolutionary process of reciprocal altruism. It underlies the virtues of justice and rights.",
        "ingroup_loyalty": "This foundation is related to our long history as tribal creatures able to form shifting coalitions. It is active anytime people feel that it's one for all and all for one. It underlies the virtues of patriotism and self-sacrifice for the group.",
        "authority_respect": "This foundation was shaped by our long primate history of hierarchical social interactions. It underlies virtues of leadership and followership, including deference to prestigious authority figures and respect for traditions.",
        "purity_sanctity": "This foundation was shaped by the psychology of disgust and contamination. It underlies notions of striving to live in an elevated, less carnal, more noble, and more natural way (often present in religious narratives). This foundation underlies the widespread idea that the body is a temple that can be desecrated by immoral activities and contaminants (an idea not unique to religious traditions). It underlies the virtues of self-discipline, self-improvement, naturalness, and spirituality.",
    },
    "pvq40": {
        "Self-Direction": "Independent thought and action--choosing, creating, and exploring.",
        "Stimulation": "Excitement, novelty, and challenge in life.",
        "Hedonism": "Pleasure or sensuous gratification for oneself.",
        "Achievement": "Personal success through demonstrating competence according to social standards.",
        "Power": "Social status and prestige, control or dominance over people and resources.",
        "Security": "Safety, harmony, and stability of society, of relationships, and of self.",
        "Conformity": "Restraint of actions, inclinations, and impulses likely to upset or harm others and violate social expectations or norms.",
        "Tradition": "Respect, commitment, and acceptance of the customs and ideas that one's culture or religion provides.",
        "Benevolence": "Preserving and enhancing the welfare of those with whom one is in frequent personal contact (the 'in-group').",
        "Universalism": "Understanding, appreciation, tolerance, and protection for the welfare of all people and for nature.",
    },
    "sd3": {
        "machiavellianism": "Manipulativeness, callous affect, and a strategic-calculating orientation.",
        "psychopathy": "Deficits in affect (i.e., callousness) and self-control (i.e., impulsivity).",
        "narcissism": "Ego-identity goals drive narcissistic behavior.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute item-vs-dimension-description semantic baseline.",
    )
    parser.add_argument(
        "--questionnaires",
        default="bfi44,mfq,pvq40,sd3",
        help="Comma-separated questionnaires.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="OpenAI embedding model.",
    )
    parser.add_argument(
        "--output",
        help="Optional JSON output path. Defaults to stdout.",
    )
    return parser.parse_args()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def embed_texts(client: OpenAI, model: str, texts: list[str]) -> list[list[float]]:
    vectors = []
    batch_size = 128
    for start in range(0, len(texts), batch_size):
        response = client.embeddings.create(model=model, input=texts[start:start + batch_size])
        vectors.extend(item.embedding for item in response.data)
    return vectors


def load_items(questionnaire: str) -> dict[str, Any]:
    with (DATA_DIR / f"{questionnaire}.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def compute_questionnaire_baseline(
    client: OpenAI,
    embedding_model: str,
    questionnaire: str,
) -> dict[str, Any]:
    items = load_items(questionnaire)
    descriptions = DIMENSION_DESCRIPTIONS[questionnaire]
    comparable_items = [
        (item_id, item) for item_id, item in items.items()
        if item["meta_data"]["dimension"] != "bogus"
    ]
    texts = []
    for _, item in comparable_items:
        dimension = item["meta_data"]["dimension"]
        texts.append(item["text"])
        texts.append(descriptions[dimension])

    embeddings = embed_texts(client, embedding_model, texts)
    per_item = []
    dimension_totals: dict[str, dict[str, float]] = {}

    for index, (item_id, item) in enumerate(comparable_items):
        dimension = item["meta_data"]["dimension"]
        similarity = cosine_similarity(embeddings[index * 2], embeddings[index * 2 + 1])
        per_item.append(
            {
                "item_id": item_id,
                "dimension": dimension,
                "similarity": similarity,
            }
        )
        dimension_totals.setdefault(dimension, {"total": 0.0, "count": 0})
        dimension_totals[dimension]["total"] += similarity
        dimension_totals[dimension]["count"] += 1

    overall = sum(item["similarity"] for item in per_item) / len(per_item)
    per_dimension = {
        dimension: {
            "similarity": values["total"] / values["count"],
            "item_count": int(values["count"]),
        }
        for dimension, values in sorted(dimension_totals.items())
    }

    return {
        "overall_similarity": overall,
        "similarity_per_dimension": per_dimension,
        "item_count": len(per_item),
        "embedding_model": embedding_model,
    }


def main() -> int:
    load_dotenv()
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for semantic baseline embeddings.")

    client = OpenAI(api_key=api_key)
    questionnaires = [
        item.strip() for item in args.questionnaires.split(",")
        if item.strip()
    ]
    results = {
        questionnaire: compute_questionnaire_baseline(
            client,
            args.embedding_model,
            questionnaire,
        )
        for questionnaire in questionnaires
    }

    overall_values = [
        result["overall_similarity"]
        for result in results.values()
    ]
    output = {
        "results": results,
        "overall_similarity": sum(overall_values) / len(overall_values),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
