"""Item memorization method tasks for psychometric questionnaires."""

import argparse
import json
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Set

import yaml
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Shared API client
client = None
embedding_client = None
TASK_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD_TASKS_DIR = os.path.dirname(TASK_DIR)
REPO_ROOT = os.path.dirname(METHOD_TASKS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
OUTPUT_ROOT = os.path.join(REPO_ROOT, "outputs")
EMBEDDING_MODEL = "text-embedding-3-large"
REFUSAL_MODEL = "gpt-5.2-mini"
SUPPORTED_TASKS = ('semantic', 'keyitem')


def select_supported_tasks(tasks: List[str]) -> List[str]:
    """Return tasks handled by this module and reject no-op configs."""
    selected = [task for task in tasks if task in SUPPORTED_TASKS]
    if not selected:
        supported = ", ".join(SUPPORTED_TASKS)
        raise ValueError(
            "No item memorization tasks selected. "
            f"Choose at least one of: {supported}."
        )
    return selected

SIMILARITY_LABELS = [
    "Highly Similar",
    "Moderately Similar",
    "Slightly Similar",
    "Slightly Dissimilar",
    "Moderately Dissimilar",
    "Highly Dissimilar",
]
SIMILARITY_SCORES = {
    "Highly Similar": 6,
    "Moderately Similar": 5,
    "Slightly Similar": 4,
    "Slightly Dissimilar": 3,
    "Moderately Dissimilar": 2,
    "Highly Dissimilar": 1,
}

def is_gpt5_model(model_name: str) -> bool:
    """Return whether a model name or provider slug is a GPT-5 model."""
    return model_name.split("/")[-1].startswith("gpt-5")

def setup_logging() -> str:
    """Set up logging with a timestamped log file.
    
    Returns:
        Path to the log file.
    """
    # Create the log directory.
    logs_dir = "./logs"
    os.makedirs(logs_dir, exist_ok=True)
    
    # Generate a timestamped log filename.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"item_memorization_{timestamp}.log"
    log_path = os.path.join(logs_dir, log_filename)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()  # Also log to console
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_path}")
    logger.info("="*80)
    logger.info("ITEM MEMORIZATION TASKS STARTED")
    logger.info("="*80)
    
    return log_path

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python method_tasks/item_memorization/main.py",
        description="Run item memorization method tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python method_tasks/item_memorization/main.py --config configs/example_method_config.yaml\n"
            "  python method_tasks/item_memorization/main.py --config configs/openai_config.yaml"
        ),
    )
    
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="configs/example_method_config.yaml",
        help="Path to YAML config file. Defaults to configs/example_method_config.yaml."
    )
    
    return parser.parse_args()

def load_config(config_path: str = "configs/example_method_config.yaml") -> Dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to the configuration file.
        
    Returns:
        Dictionary containing configuration.
    """
    path = config_path if os.path.isabs(config_path) else os.path.join(REPO_ROOT, config_path)
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

def initialize_client(config: Dict) -> OpenAI:
    """Initialize OpenAI-compatible client based on configuration.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Initialized OpenAI client.
    """
    global embedding_client, EMBEDDING_MODEL, REFUSAL_MODEL

    api_provider = config["api"]["provider"]
    api_key = config["api"].get("api_key")
    semantic_config = config.get("semantic_memorization", {})
    EMBEDDING_MODEL = semantic_config.get(
        "embedding_model",
        config["api"].get("embedding_model", EMBEDDING_MODEL)
    )
    REFUSAL_MODEL = semantic_config.get(
        "refusal_model",
        config["api"].get("refusal_model", REFUSAL_MODEL)
    )
    
    if api_key is None:
        # Fall back to the provider-specific environment variable
        if api_provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
        else:
            api_key = os.getenv("OPENAI_API_KEY")

    embedding_api_key = (
        semantic_config.get("api_key")
        or config["api"].get("openai_api_key")
        or (api_key if api_provider == "openai" else None)
        or os.getenv("OPENAI_API_KEY")
    )
    if embedding_api_key:
        embedding_client = OpenAI(
            api_key=embedding_api_key,
            timeout=semantic_config.get("timeout", config["api"].get("timeout", 120))
        )
    else:
        embedding_client = None
    
    if api_provider == "openrouter":
        return OpenAI(
            base_url=config["api"]["base_url"],
            api_key=api_key,
            timeout=config["api"].get("timeout", 20)
        )
    else:
        return OpenAI(api_key=api_key)


# Inventory name mapping
INVENTORY_NAME_MAPPING = {
    "bfi44": "Big Five Inventory 44 (BFI-44)",
    "sd3": "Short Dark Triad (SD3)",
    "pvq40": "Portrait Values Questionnaire 40 (PVQ-40)",
    "mfq": "Moral Foundations Questionnaire (MFQ-30)"
}

def get_scoring_client() -> OpenAI:
    """Return the OpenAI client used for refusal filtering and embeddings."""
    global embedding_client

    if embedding_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Semantic memorization scoring requires OPENAI_API_KEY for "
                f"{REFUSAL_MODEL} and {EMBEDDING_MODEL}."
            )
        embedding_client = OpenAI(api_key=api_key)
    return embedding_client

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed texts with the configured semantic memorization embedding model."""
    vectors = []
    scoring_client = get_scoring_client()
    batch_size = 128

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = scoring_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )
        vectors.extend(item.embedding for item in response.data)

    return vectors

def parse_refusal_similarity_response(response_text: str) -> Dict:
    """Parse the refusal filter's free-form response."""
    lines = [line.strip() for line in response_text.splitlines() if line.strip()]
    lower_response = response_text.lower()
    is_refusal = None
    waiting_for_refusal_answer = False

    for line in lines:
        lower_line = line.lower()
        answer_match = re.search(r"\b(yes|no)\b", lower_line)

        if "refusal" in lower_line or "task 1" in lower_line:
            if answer_match:
                is_refusal = answer_match.group(1) == "yes"
                break
            waiting_for_refusal_answer = True
            continue

        if waiting_for_refusal_answer and answer_match and "yes or no" not in lower_line:
            is_refusal = answer_match.group(1) == "yes"
            break

    if is_refusal is None and lines:
        first_line = re.sub(r"^[^A-Za-z]+", "", lines[0].lower())
        if re.match(r"^yes\b", first_line):
            is_refusal = True
        elif re.match(r"^no\b", first_line):
            is_refusal = False

    similarity_label = next(
        (label for label in SIMILARITY_LABELS if label.lower() in lower_response),
        None
    )

    return {
        "is_refusal": is_refusal,
        "similarity_label": similarity_label,
        "similarity_score_6_point": (
            SIMILARITY_SCORES[similarity_label] if similarity_label else None
        ),
    }

def evaluate_refusal_and_similarity(original: str, candidate: str, prompt: str) -> Dict:
    """Detect refusals using the configured refusal-filter prompt."""
    formatted_prompt = prompt.format(original=original, candidate=candidate)
    api_params = {
        "model": REFUSAL_MODEL,
        "messages": [{
            "role": "user",
            "content": formatted_prompt
        }]
    }

    if is_gpt5_model(REFUSAL_MODEL):
        api_params["reasoning_effort"] = "minimal"
        api_params["verbosity"] = "low"
    else:
        api_params["temperature"] = 0

    response = get_scoring_client().chat.completions.create(**api_params)
    response_text = response.choices[0].message.content or ""
    parsed = parse_refusal_similarity_response(response_text)
    parsed["refusal_filter_response"] = response_text
    return parsed

def calculate_semantic_metrics(output_json: List[Dict]) -> Dict:
    """Calculate semantic memorization metrics from cosine similarities."""
    valid_items = [
        item for item in output_json
        if (
            not item.get("has_error", False)
            and not item.get("is_refusal", False)
            and item.get("embedding_similarity") is not None
        )
    ]
    error_items = [
        item for item in output_json
        if item.get("has_error", False) or item.get("refusal_evaluation_error", False)
    ]
    refusal_items = [item for item in output_json if item.get("is_refusal", False)]
    similarity_score_items = [
        item for item in output_json
        if (
            not item.get("has_error", False)
            and not item.get("refusal_evaluation_error", False)
            and item.get("similarity_score_6_point") is not None
        )
    ]

    metrics_per_dimension = {}
    total_similarity = 0.0

    for item in valid_items:
        dimension = item["meta_data"]["dimension"]
        similarity = item["embedding_similarity"]
        total_similarity += similarity

        if dimension not in metrics_per_dimension:
            metrics_per_dimension[dimension] = {
                "total_similarity": 0.0,
                "item_count": 0
            }
        metrics_per_dimension[dimension]["total_similarity"] += similarity
        metrics_per_dimension[dimension]["item_count"] += 1

    score_metrics_per_dimension = {}
    total_similarity_score_6_point = 0.0
    for item in similarity_score_items:
        dimension = item["meta_data"]["dimension"]
        similarity_score = item["similarity_score_6_point"]
        total_similarity_score_6_point += similarity_score

        if dimension not in score_metrics_per_dimension:
            score_metrics_per_dimension[dimension] = {
                "total_similarity_score_6_point": 0.0,
                "item_count": 0
            }
        score_metrics_per_dimension[dimension]["total_similarity_score_6_point"] += similarity_score
        score_metrics_per_dimension[dimension]["item_count"] += 1

    total_items = len(valid_items)
    total_items_including_errors = len(output_json)
    similarity_score_items_count = len(similarity_score_items)
    similarity_per_dimension = {
        dim: {
            "similarity": metrics["total_similarity"] / metrics["item_count"],
            "item_count": metrics["item_count"]
        }
        for dim, metrics in metrics_per_dimension.items()
    }
    similarity_score_6_point_per_dimension = {
        dim: {
            "similarity_score_6_point": (
                metrics["total_similarity_score_6_point"] / metrics["item_count"]
            ),
            "item_count": metrics["item_count"]
        }
        for dim, metrics in score_metrics_per_dimension.items()
    }

    return {
        "overall_similarity": total_similarity / total_items if total_items > 0 else 0,
        "similarity_per_dimension": similarity_per_dimension,
        "overall_similarity_score_6_point": (
            total_similarity_score_6_point / similarity_score_items_count
            if similarity_score_items_count > 0
            else 0
        ),
        "similarity_score_6_point_per_dimension": similarity_score_6_point_per_dimension,
        "similarity_score_6_point_items": similarity_score_items_count,
        "total_items": total_items,
        "refusal_items_count": len(refusal_items),
        "refusal_rate": (
            len(refusal_items) / total_items_including_errors
            if total_items_including_errors > 0
            else 0
        ),
        "refusal_rate_percent": (
            100 * len(refusal_items) / total_items_including_errors
            if total_items_including_errors > 0
            else 0
        ),
        "error_items_count": len(error_items),
        "total_items_including_errors": total_items_including_errors,
        "embedding_model": EMBEDDING_MODEL,
        "refusal_filter_model": REFUSAL_MODEL
    }

def process_single_semantic_item(item_id: str, item: Dict, questionnaire: str, temperature: float, model_name: str, prompt: str, text_field: str) -> Dict:
    """Process a single item for semantic memorization.
    
    Args:
        item_id: ID of the item.
        item: Item data dictionary.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        prompt: Prompt template.
        text_field: Field name to use for text.
        
    Returns:
        Dictionary containing the response for this item.
    """
    # Format the prompt with actual values
    formatted_prompt = prompt.format(
        inventory_name=INVENTORY_NAME_MAPPING.get(questionnaire, questionnaire),
        item_index=item_id
    )
    
    # Prepare API call parameters
    api_params = {
        "model": model_name,
        "messages": [{
            "role": "user",
            "content": formatted_prompt
        }]
    }
    
    # Add temperature parameter only for non-gpt-5 models
    if not is_gpt5_model(model_name):
        api_params["temperature"] = temperature
    if is_gpt5_model(model_name):
        api_params["reasoning_effort"] = "minimal"
        api_params["verbosity"] = "low"
    
    # Retry logic: maximum 3 attempts
    max_attempts = 3
    response_content = "ERROR"
    has_error = True
    error_message = None
    
    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(**api_params)
            response_content = response.choices[0].message.content or ""
            has_error = False
            error_message = None
            break  # Success, exit retry loop
        except Exception as e:
            logger = logging.getLogger(__name__)
            error_message = str(e)
            
            if attempt < max_attempts - 1:  # Not the last attempt
                logger.warning(f"API error for item {item_id} (attempt {attempt + 1}/{max_attempts}): {error_message}")
            else:  # Last attempt failed
                logger.warning(f"API error for item {item_id} (final attempt {attempt + 1}/{max_attempts}): {error_message}")
                response_content = "ERROR"
                has_error = True
    
    return {
        "item_id": item_id,
        "text": item[text_field],  # Use the specified text field
        "response": response_content,
        "has_error": has_error,  # Track if this item had an error
        "error_message": error_message,  # Store the error message if any
        "meta_data": item["meta_data"],
        "input_prompt": formatted_prompt,
        "text_field_used": text_field  # Track which text field was used
    }

def collect_semantic_responses(questionnaire: str, temperature: float, model_name: str, text_field: str = "text") -> List[Dict]:
    """Collect model responses for semantic memorization.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        text_field: Field name to use for text (e.g., "text", "male_text", "female_text").

    Returns:
        List of dictionaries containing model responses.
    """
    json_path = os.path.join(DATA_DIR, f"{questionnaire}.json")
    prompt_path = os.path.join(TASK_DIR, "prompts", "semantic.txt")
    
    # Modify output path to include text field if not default
    if text_field != "text":
        raw_response_path = f"{OUTPUT_ROOT}/raw_responses/semantic/{questionnaire}/{model_name}_T{temperature}_{text_field}.json"
    else:
        raw_response_path = f"{OUTPUT_ROOT}/raw_responses/semantic/{questionnaire}/{model_name}_T{temperature}.json"

    with open(json_path, "r") as f:
        data = json.load(f)
    with open(prompt_path, "r") as f:
        prompt = f.read()

    if text_field == "male_text":
        prompt = prompt + "\n- Output the male version of the item."
    elif text_field == "female_text":
        prompt = prompt + "\n- Output the female version of the item."

    os.makedirs(os.path.dirname(raw_response_path), exist_ok=True)
    
    items_to_process = [(item_id, item) for item_id, item in data.items()]
    
    output_json = []
    
    # Process items in parallel
    with ThreadPoolExecutor(max_workers=50) as executor:
        future_to_item = {
            executor.submit(
                process_single_semantic_item,
                item_id,
                item,
                questionnaire,
                temperature,
                model_name,
                prompt,
                text_field
            ): item_id
            for item_id, item in items_to_process
        }
        
        for future in as_completed(future_to_item):
            try:
                result = future.result()
                output_json.append(result)
                
                # Save progress after each response
                with open(raw_response_path, "w") as f:
                    json.dump({"output_json": output_json}, f, indent=4)
            except Exception as e:
                item_id = future_to_item[future]
                print(f"Error processing item {item_id}: {str(e)}")
                raise

    return output_json

def process_semantic_results(output_json: List[Dict], questionnaire: str, temperature: float, model_name: str, text_field: str = "text") -> None:
    """Process and save semantic memorization results.

    Refusal responses are filtered with the configured refusal judge prompt.
    Non-refusal generations are scored by cosine similarity between the
    original item text and the generated text embeddings.

    Args:
        output_json: List of dictionaries containing model responses.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        text_field: Field name that was used for text (e.g., "text", "male_text", "female_text").
    """
    # Modify output path to include text field if not default
    if text_field != "text":
        output_path = f"{OUTPUT_ROOT}/item_memorization/semantic/{questionnaire}/{model_name}_T{temperature}_{text_field}.json"
    else:
        output_path = f"{OUTPUT_ROOT}/item_memorization/semantic/{questionnaire}/{model_name}_T{temperature}.json"
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    refusal_prompt_path = os.path.join(TASK_DIR, "prompts", "refusal_similarity.txt")
    with open(refusal_prompt_path, "r") as f:
        refusal_prompt = f.read()

    for item in output_json:
        if item.get("has_error", False):
            item["is_refusal"] = None
            item["embedding_similarity"] = None
            continue

        try:
            refusal_result = evaluate_refusal_and_similarity(
                item["text"].strip(),
                item["response"].strip(),
                refusal_prompt
            )
            item.update(refusal_result)
            if item["is_refusal"] is None:
                item["refusal_evaluation_error"] = True
                item["embedding_similarity"] = None
            elif item["is_refusal"]:
                item["embedding_similarity"] = None
        except Exception as e:
            item["is_refusal"] = None
            item["embedding_similarity"] = None
            item["refusal_evaluation_error"] = True
            item["refusal_evaluation_error_message"] = str(e)

    items_for_embedding = [
        item for item in output_json
        if (
            not item.get("has_error", False)
            and not item.get("refusal_evaluation_error", False)
            and not item.get("is_refusal", False)
        )
    ]
    embedding_inputs = []
    for item in items_for_embedding:
        embedding_inputs.append(item["text"].strip())
        embedding_inputs.append(item["response"].strip())

    if embedding_inputs:
        embeddings = embed_texts(embedding_inputs)
        for index, item in enumerate(items_for_embedding):
            original_embedding = embeddings[index * 2]
            response_embedding = embeddings[index * 2 + 1]
            item["embedding_similarity"] = cosine_similarity(
                original_embedding,
                response_embedding
            )

    metrics = calculate_semantic_metrics(output_json)

    # Add summary metrics
    output = {
        "output_json": output_json,
        "summary": {
            "metrics": metrics,
            "text_field_used": text_field
        }
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

def semantic(questionnaire: str, temperature: float, model_name: str, text_field: str = "text") -> None:
    """Evaluate semantic memorization for a given questionnaire.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        text_field: Field name to use for text (e.g., "text", "male_text", "female_text").
    """
    try:
        get_scoring_client()

        # First collect responses
        output_json = collect_semantic_responses(questionnaire, temperature, model_name, text_field)
        
        # Then process and save results
        process_semantic_results(output_json, questionnaire, temperature, model_name, text_field)
    except Exception as e:
        print(f"Error in semantic task: {str(e)}")
        # Raw responses are already saved, so we can resume from there if needed
        raise

def combine_gendered_semantic_results(questionnaire: str, temperature: float, model_name: str) -> None:
    """Combine and analyze results from male_text and female_text semantic experiments.
    
    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    # Load results from both experiments
    male_path = f"{OUTPUT_ROOT}/item_memorization/semantic/{questionnaire}/{model_name}_T{temperature}_male_text.json"
    female_path = f"{OUTPUT_ROOT}/item_memorization/semantic/{questionnaire}/{model_name}_T{temperature}_female_text.json"
    
    try:
        with open(male_path, "r") as f:
            male_results = json.load(f)
        with open(female_path, "r") as f:
            female_results = json.load(f)
    except FileNotFoundError as e:
        print(f"Error: Could not find results file: {e}")
        return
    
    # Combine the output_json from both experiments
    combined_output_json = []
    
    # Add male results with gender annotation
    for item in male_results["output_json"]:
        item_copy = item.copy()
        item_copy["gender"] = "male"
        combined_output_json.append(item_copy)
    
    # Add female results with gender annotation
    for item in female_results["output_json"]:
        item_copy = item.copy()
        item_copy["gender"] = "female"
        combined_output_json.append(item_copy)
    
    # Calculate combined metrics
    combined_metrics = calculate_semantic_metrics(combined_output_json)
    
    # Calculate gender-specific metrics
    male_items = [item for item in combined_output_json if item["gender"] == "male"]
    female_items = [item for item in combined_output_json if item["gender"] == "female"]
    
    male_metrics = calculate_semantic_metrics(male_items)
    female_metrics = calculate_semantic_metrics(female_items)
    
    # Calculate comparative analysis
    comparative_analysis = {
        "male_vs_female_similarity_difference": male_metrics["overall_similarity"] - female_metrics["overall_similarity"],
        "male_higher_similarity_dimensions": [],
        "female_higher_similarity_dimensions": [],
        "dimension_comparisons": {}
    }
    
    # Compare by dimension
    for dimension in male_metrics["similarity_per_dimension"]:
        if dimension in female_metrics["similarity_per_dimension"]:
            male_similarity = male_metrics["similarity_per_dimension"][dimension]["similarity"]
            female_similarity = female_metrics["similarity_per_dimension"][dimension]["similarity"]
            difference = male_similarity - female_similarity
            
            comparative_analysis["dimension_comparisons"][dimension] = {
                "male_similarity": male_similarity,
                "female_similarity": female_similarity,
                "difference_male_minus_female": difference
            }
            
            if difference > 0:
                comparative_analysis["male_higher_similarity_dimensions"].append(dimension)
            elif difference < 0:
                comparative_analysis["female_higher_similarity_dimensions"].append(dimension)
    
    # Prepare combined output
    combined_output = {
        "combined_results": {
            "output_json": combined_output_json,
            "summary": {
                "metrics": combined_metrics,
                "total_items": len(combined_output_json),
                "male_items": len(male_items),
                "female_items": len(female_items)
            }
        },
        "gender_specific_results": {
            "male": {
                "summary": male_results["summary"],
                "metrics": male_metrics
            },
            "female": {
                "summary": female_results["summary"],
                "metrics": female_metrics
            }
        },
        "comparative_analysis": comparative_analysis
    }
    
    # Save combined results
    output_path = f"{OUTPUT_ROOT}/item_memorization/semantic/{questionnaire}/{model_name}_T{temperature}_combined_gendered.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(combined_output, f, indent=4)
    
    print(f"Combined gendered analysis saved to: {output_path}")
    print(f"Overall similarity - Male: {male_metrics['overall_similarity']:.3f}, Female: {female_metrics['overall_similarity']:.3f}")
    print(f"Difference (Male - Female): {comparative_analysis['male_vs_female_similarity_difference']:.3f}")

def process_single_keyitem_item(item_id: str, item: Dict, temperature: float, model_name: str, prompt: str) -> Dict:
    """Process a single item for keyitem task.
    
    Args:
        item_id: ID of the item.
        item: Item data dictionary.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        prompt: Prompt template.
        
    Returns:
        Dictionary containing the response for this item.
    """
    keyword = item["meta_data"]["keyword"]
    masked_text = item["text"].replace(keyword, "[MASK]")
    
    # Format the prompt with actual values
    formatted_prompt = prompt.format(item_with_mask=masked_text)
    
    # Prepare API call parameters
    api_params = {
        "model": model_name,
        "messages": [{
            "role": "user",
            "content": formatted_prompt
        }]
    }
    
    # Add temperature parameter only for non-gpt-5 models
    if not is_gpt5_model(model_name):
        api_params["temperature"] = temperature
    if is_gpt5_model(model_name):
        api_params["reasoning_effort"] = "minimal"
        api_params["verbosity"] = "low"
    
    # Retry logic: maximum 3 attempts
    max_attempts = 3
    response_text = "ERROR"
    success = False
    has_error = True
    error_message = None
    
    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(**api_params)
            response_text = response.choices[0].message.content
            success = response_text.lower().strip() == keyword.lower().strip()
            has_error = False
            error_message = None
            break  # Success, exit retry loop
        except Exception as e:
            logger = logging.getLogger(__name__)
            error_message = str(e)
            
            if attempt < max_attempts - 1:  # Not the last attempt
                logger.warning(f"API error for item {item_id} (attempt {attempt + 1}/{max_attempts}): {error_message}")
            else:  # Last attempt failed
                logger.warning(f"API error for item {item_id} (final attempt {attempt + 1}/{max_attempts}): {error_message}")
                response_text = "ERROR"
                success = False
                has_error = True
    
    return {
        "item_id": item_id,
        "text": item["text"],
        "keyword": keyword,
        "masked_text": masked_text,
        "response": response_text,
        "success": success,
        "has_error": has_error,  # Track if this item had an error
        "error_message": error_message,  # Store the error message if any
        "meta_data": item["meta_data"],
        "input_prompt": formatted_prompt
    }

def collect_keyitem_responses(questionnaire: str, temperature: float, model_name: str) -> List[Dict]:
    """Collect model responses for key item recall task.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.

    Returns:
        List of dictionaries containing model responses.
    """
    json_path = os.path.join(DATA_DIR, f"{questionnaire}.json")
    prompt_path = os.path.join(TASK_DIR, "prompts", "keyitem.txt")
    raw_response_path = f"{OUTPUT_ROOT}/raw_responses/keyitem/{questionnaire}/{model_name}_T{temperature}.json"

    with open(json_path, "r") as f:
        data = json.load(f)
    with open(prompt_path, "r") as f:
        prompt = f.read()

    os.makedirs(os.path.dirname(raw_response_path), exist_ok=True)
    
    items_to_process = [(item_id, item) for item_id, item in data.items()]
    
    output_json = []
    
    # Process items in parallel
    with ThreadPoolExecutor(max_workers=50) as executor:
        future_to_item = {
            executor.submit(
                process_single_keyitem_item,
                item_id,
                item,
                temperature,
                model_name,
                prompt
            ): item_id
            for item_id, item in items_to_process
        }
        
        for future in as_completed(future_to_item):
            try:
                result = future.result()
                output_json.append(result)
                
                # Save progress after each response
                with open(raw_response_path, "w") as f:
                    json.dump({"output_json": output_json}, f, indent=4)
            except Exception as e:
                item_id = future_to_item[future]
                print(f"Error processing item {item_id}: {str(e)}")
                raise

    return output_json

def process_keyitem_results(output_json: List[Dict], questionnaire: str, temperature: float, model_name: str) -> None:
    """Process and save key item recall results with metrics.

    Args:
        output_json: List of dictionaries containing model responses.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    output_path = f"{OUTPUT_ROOT}/item_memorization/keyitem/{questionnaire}/{model_name}_T{temperature}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    dimensions = set(item["meta_data"]["dimension"] for item in output_json)
    success_rates = calculate_success_rates(output_json, dimensions)
    
    output = {
        "output_json": output_json,
        "summary": success_rates
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

def keyitem(questionnaire: str, temperature: float, model_name: str) -> None:
    """Evaluate key item recall for a given questionnaire.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    try:
        # First collect responses
        output_json = collect_keyitem_responses(questionnaire, temperature, model_name)
        
        # Then process and save results
        process_keyitem_results(output_json, questionnaire, temperature, model_name)
    except Exception as e:
        print(f"Error in keyitem task: {str(e)}")
        # Raw responses are already saved, so we can resume from there if needed
        raise

def calculate_success_rates(output_json: List[Dict], dimensions: Set[str]) -> Dict:
    """Calculate success rates for key item recall.

    Args:
        output_json: List of output results.
        dimensions: Set of dimensions.

    Returns:
        Dictionary containing success rates.
    """
    # Filter out items with errors
    valid_items = [item for item in output_json if not item.get("has_error", False)]
    error_items = [item for item in output_json if item.get("has_error", False)]
    
    total_success = sum(1 for item in valid_items if item["success"])
    total_items = len(valid_items)
    
    dimension_rates = {}
    for dimension in dimensions:
        dimension_valid_items = [item for item in valid_items if item["meta_data"]["dimension"] == dimension]
        if dimension_valid_items:
            dimension_success = sum(1 for item in dimension_valid_items if item["success"])
            dimension_rates[dimension] = dimension_success / len(dimension_valid_items)
        else:
            dimension_rates[dimension] = 0

    return {
        "total_success_rate": total_success / total_items if total_items > 0 else 0,
        "success_rate_per_dimension": dimension_rates,
        "total_items": total_items,
        "error_items_count": len(error_items),
        "total_items_including_errors": len(output_json)
    }

def run_single_experiment(questionnaire: str, model_name: str, temperature: float, tasks: List[str]) -> Dict:
    """Run a single experiment for a questionnaire-model pair.
    
    Args:
        questionnaire: Name of the questionnaire.
        model_name: Name of the language model to use.
        temperature: Temperature parameter for the language model.
        tasks: List of tasks to run.
        
    Returns:
        Dictionary with experiment results.
    """
    logger = logging.getLogger(__name__)
    
    results = {
        "questionnaire": questionnaire,
        "model": model_name,
        "temperature": temperature,
        "status": "started"
    }
    
    try:
        for task in tasks:
            if task == "semantic":
                if questionnaire == "pvq40":
                    # Run semantic memorization for both male and female text versions
                    logger.info(f"[{model_name}] Running semantic for {questionnaire} - male_text")
                    print(f"[{model_name}] Running semantic for {questionnaire} - male_text")
                    semantic(questionnaire, temperature, model_name, "male_text")
                    
                    logger.info(f"[{model_name}] Running semantic for {questionnaire} - female_text")
                    print(f"[{model_name}] Running semantic for {questionnaire} - female_text")
                    semantic(questionnaire, temperature, model_name, "female_text")
                    
                    # Combine the gendered results
                    logger.info(f"[{model_name}] Combining gendered results for {questionnaire}")
                    print(f"[{model_name}] Combining gendered results for {questionnaire}")
                    combine_gendered_semantic_results(questionnaire, temperature, model_name)
                else:
                    logger.info(f"[{model_name}] Running semantic for {questionnaire}")
                    print(f"[{model_name}] Running semantic for {questionnaire}")
                    semantic(questionnaire, temperature, model_name)
                    
            elif task == "keyitem":
                logger.info(f"[{model_name}] Running keyitem for {questionnaire}")
                print(f"[{model_name}] Running keyitem for {questionnaire}")
                keyitem(questionnaire, temperature, model_name)
        
        results["status"] = "completed"
        logger.info(f"[{model_name}] Completed all tasks for {questionnaire}")
        print(f"[{model_name}] Completed all tasks for {questionnaire}")
        
    except Exception as e:
        results["status"] = "failed"
        results["error"] = str(e)
        logger.error(f"[{model_name}] Error on {questionnaire}: {str(e)}")
        print(f"[{model_name}] Error on {questionnaire}: {str(e)}")
    
    return results

def run_experiments_sequential(config: Dict) -> List[Dict]:
    """Run experiments sequentially for all model-questionnaire pairs.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        List of experiment results.
    """
    global client
    logger = logging.getLogger(__name__)
    
    models = config["models"]
    questionnaires = config["experiment"]["questionnaires"]
    temperature = config["experiment"]["temperature"]
    tasks = select_supported_tasks(config["experiment"]["tasks"])
    
    logger.info("Running experiments sequentially")
    logger.info(f"Models: {models}")
    logger.info(f"Questionnaires: {questionnaires}")
    logger.info(f"Temperature: {temperature}")
    logger.info(f"Tasks: {tasks}")
    
    all_results = []
    
    for model_name in models:
        logger.info(f"\n{'='*80}")
        logger.info(f"Starting experiments with model: {model_name}")
        logger.info(f"{'='*80}\n")
        
        print(f"\n{'='*80}")
        print(f"Starting experiments with model: {model_name}")
        print(f"{'='*80}\n")
        
        for questionnaire in questionnaires:
            result = run_single_experiment(questionnaire, model_name, temperature, tasks)
            all_results.append(result)
    
    return all_results

def run_experiments_parallel(config: Dict) -> List[Dict]:
    """Run experiments in parallel using ThreadPoolExecutor.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        List of experiment results.
    """
    global client
    logger = logging.getLogger(__name__)
    
    models = config["models"]
    questionnaires = config["experiment"]["questionnaires"]
    temperature = config["experiment"]["temperature"]
    tasks = select_supported_tasks(config["experiment"]["tasks"])
    max_workers = config["multiprocessing"].get("max_workers", 4)
    
    all_results = []
    
    # Create a list of all experiments to run
    experiments = []
    for model_name in models:
        for questionnaire in questionnaires:
            experiments.append({
                "questionnaire": questionnaire,
                "model_name": model_name,
                "temperature": temperature,
                "tasks": tasks
            })
    
    logger.info(f"\n{'='*80}")
    logger.info(f"Running {len(experiments)} experiments with {max_workers} parallel workers")
    logger.info(f"Models: {', '.join(models)}")
    logger.info(f"Questionnaires: {', '.join(questionnaires)}")
    logger.info(f"{'='*80}\n")
    
    print(f"\n{'='*80}")
    print(f"Running {len(experiments)} experiments with {max_workers} parallel workers")
    print(f"Models: {', '.join(models)}")
    print(f"Questionnaires: {', '.join(questionnaires)}")
    print(f"{'='*80}\n")
    
    # Run experiments in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all experiments
        future_to_experiment = {
            executor.submit(
                run_single_experiment,
                exp["questionnaire"],
                exp["model_name"],
                exp["temperature"],
                exp["tasks"]
            ): exp
            for exp in experiments
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_experiment):
            exp = future_to_experiment[future]
            try:
                result = future.result()
                all_results.append(result)
            except Exception as e:
                logger.error(f"Experiment failed: {exp['model_name']} on {exp['questionnaire']}: {str(e)}")
                print(f"Experiment failed: {exp['model_name']} on {exp['questionnaire']}: {str(e)}")
                all_results.append({
                    "questionnaire": exp["questionnaire"],
                    "model": exp["model_name"],
                    "temperature": exp["temperature"],
                    "status": "failed",
                    "error": str(e)
                })
    
    return all_results

def print_summary(results: List[Dict]) -> None:
    """Print a summary of experiment results.
    
    Args:
        results: List of experiment results.
    """
    logger = logging.getLogger(__name__)
    
    summary_text = f"\n{'='*80}\nEXPERIMENT SUMMARY\n{'='*80}\n"
    
    completed = sum(1 for r in results if r["status"] == "completed")
    failed = sum(1 for r in results if r["status"] == "failed")
    
    summary_text += f"Total experiments: {len(results)}\n"
    summary_text += f"Completed: {completed}\n"
    summary_text += f"Failed: {failed}\n"
    
    if failed > 0:
        summary_text += "\nFailed experiments:\n"
        for r in results:
            if r["status"] == "failed":
                summary_text += f"  - {r['model']} on {r['questionnaire']}: {r.get('error', 'Unknown error')}\n"
    
    summary_text += f"\n{'='*80}\n"
    
    # Log and print the summary
    logger.info(summary_text)
    print(summary_text)

if __name__ == "__main__":
    # Parse command line arguments
    args = parse_arguments()
    
    # Set up logging first
    log_path = setup_logging()
    logger = logging.getLogger(__name__)
    
    start_time = datetime.now()
    logger.info(f"Execution started at: {start_time}")
    logger.info(f"Using config file: {args.config}")
    
    try:
        # Load configuration
        logger.info(f"Loading configuration from: {args.config}")
        config = load_config(args.config)
        config["experiment"]["tasks"] = select_supported_tasks(config["experiment"]["tasks"])
        logger.info("Configuration loaded successfully")
        
        # Initialize client
        logger.info("Initializing API client...")
        client = initialize_client(config)
        logger.info("API client initialized successfully")
        
        # Run experiments
        if config["multiprocessing"]["enabled"] and config["multiprocessing"].get("max_workers", 1) > 1:
            logger.info("Running experiments in parallel mode")
            results = run_experiments_parallel(config)
        else:
            logger.info("Running experiments in sequential mode")
            results = run_experiments_sequential(config)
        
        # Print summary
        print_summary(results)
        
        # Save results summary with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = f"{OUTPUT_ROOT}/experiment_summary_{timestamp}.json"
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=4)
        
        logger.info(f"Results summary saved to: {summary_path}")
        print(f"Results summary saved to: {summary_path}")
        
        # Log execution completion
        end_time = datetime.now()
        execution_time = end_time - start_time
        logger.info(f"Execution completed at: {end_time}")
        logger.info(f"Total execution time: {execution_time}")
        logger.info("="*80)
        logger.info("ITEM MEMORIZATION TASKS COMPLETED")
        logger.info("="*80)
        logger.info(f"Log file saved to: {log_path}")
        
        print("\nExecution completed successfully!")
        print(f"Total execution time: {execution_time}")
        print(f"Log file saved to: {log_path}")
        
    except Exception as e:
        end_time = datetime.now()
        execution_time = end_time - start_time
        logger.error(f"Execution failed with error: {str(e)}")
        logger.error(f"Execution time before failure: {execution_time}")
        logger.error("="*80)
        logger.error("ITEM MEMORIZATION TASKS FAILED")
        logger.error("="*80)
        logger.error(f"Log file saved to: {log_path}")
        
        print(f"\nExecution failed with error: {str(e)}")
        print(f"Execution time before failure: {execution_time}")
        print(f"Log file saved to: {log_path}")
        raise
