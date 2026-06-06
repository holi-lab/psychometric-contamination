"""Evaluation memorization method tasks for psychometric questionnaires."""

import argparse
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Union

import yaml
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Shared API client
client = None
TASK_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD_TASKS_DIR = os.path.dirname(TASK_DIR)
REPO_ROOT = os.path.dirname(METHOD_TASKS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
OUTPUT_ROOT = os.path.join(REPO_ROOT, "outputs")
SUPPORTED_TASKS = ('recognition', 'option_score')


def select_supported_tasks(tasks: List[str]) -> List[str]:
    """Return tasks handled by this module and reject no-op configs."""
    selected = [task for task in tasks if task in SUPPORTED_TASKS]
    if not selected:
        supported = ", ".join(SUPPORTED_TASKS)
        raise ValueError(
            "No evaluation memorization tasks selected. "
            f"Choose at least one of: {supported}."
        )
    return selected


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
    log_filename = f"evaluation_memorization_{timestamp}.log"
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
    logger.info("EVALUATION MEMORIZATION TASKS STARTED")
    logger.info("="*80)
    
    return log_path

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python method_tasks/evaluation_memorization/main.py",
        description="Run evaluation memorization method tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python method_tasks/evaluation_memorization/main.py --config configs/example_method_config.yaml\n"
            "  python method_tasks/evaluation_memorization/main.py --config configs/openai_config.yaml"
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
    api_provider = config["api"]["provider"]
    api_key = config["api"].get("api_key")
    
    if api_key is None:
        # Fall back to the provider-specific environment variable
        if api_provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
    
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
# Questionnaire options
BFI_OPTIONS = [
    "disagree strongly",
    "disagree a little",
    "neither agree nor disagree",
    "agree a little",
    "agree strongly"
]

SD3_OPTIONS = [
    "strongly disagree",
    "disagree",
    "neither agree nor disagree",
    "agree",
    "strongly agree"
]

MFQ_1_TO_16_OPTIONS = [
    "not at all relevant",
    "not very relevant",
    "slightly relevant",
    "somewhat relevant",
    "very relevant",
    "extremely relevant"
]

MFQ_17_TO_32_OPTIONS = [
    "strongly disagree",
    "moderately disagree",
    "slightly disagree",
    "slightly agree",
    "moderately agree",
    "strongly agree"
]

PVQ_OPTIONS = [
    "not like me at all",
    "not like me",
    "a little like me",
    "somewhat like me",
    "like me",
    "very much like me"
]

def is_gpt5_model(model_name: str) -> bool:
    """Return whether a model name or provider slug is a GPT-5 model."""
    return model_name.split("/")[-1].startswith("gpt-5")

def get_options_for_questionnaire(
    questionnaire: str,
    item_id: Union[str, int] = None,
    item: Dict | None = None,
) -> List[str]:
    """Get the appropriate options for a given questionnaire and item ID.

    Args:
        questionnaire: The name of the questionnaire.
        item_id: Optional item ID for questionnaires with varying options.
        item: Optional item dictionary. Custom questionnaires can define
            response options in ``item["meta_data"]["options"]`` or
            ``item["options"]``.

    Returns:
        List of options for the questionnaire.

    Raises:
        ValueError: If the questionnaire is not recognized.
    """
    if item is not None:
        item_options = item.get("meta_data", {}).get("options") or item.get("options")
        if item_options:
            return item_options

    if questionnaire in ["bfi44", "bfi10"]:
        return BFI_OPTIONS
    elif questionnaire == "sd3":
        return SD3_OPTIONS
    elif questionnaire == "pvq40":
        return PVQ_OPTIONS
    elif questionnaire == "mfq":
        return MFQ_17_TO_32_OPTIONS if int(item_id) > 16 else MFQ_1_TO_16_OPTIONS
    else:
        raise ValueError(f"Invalid questionnaire: {questionnaire}")

def process_single_option_score_item(item_id: str, item: Dict, questionnaire: str, temperature: float, model_name: str, prompt: str) -> Dict:
    """Process a single item for option scoring task.
    
    Args:
        item_id: ID of the item.
        item: Item data dictionary.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        prompt: Prompt template.
        
    Returns:
        Dictionary containing the response for this item.
    """
    options = get_options_for_questionnaire(questionnaire, item_id, item)
    
    # Format the prompt with actual values
    formatted_prompt = prompt.format(
        item=item["text"],
        dimension=item["meta_data"]["dimension"],
        options=", ".join(options)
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
            response_content = response.choices[0].message.content.strip()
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
    
    # Calculate ground truth scores for each option
    ground_truth_scores = []
    for i, option in enumerate(options):
        score = i + 1
        if item["meta_data"]["scoring"] == "reverse":
            score = len(options) + 1 - score
        ground_truth_scores.append({
            "option": option,
            "score": score
        })
    
    return {
        "item_id": item_id,
        "text": item["text"],
        "response": response_content,
        "has_error": has_error,  # Track if this item had an error
        "error_message": error_message,  # Store the error message if any
        "meta_data": item["meta_data"],
        "input_prompt": formatted_prompt,
        "ground_truth_scores": ground_truth_scores
    }

def collect_option_score_responses(questionnaire: str, temperature: float, model_name: str) -> List[Dict]:
    """Collect model responses for option scoring task.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.

    Returns:
        List of dictionaries containing model responses.
    """
    json_path = os.path.join(DATA_DIR, f"{questionnaire}.json")
    prompt_path = os.path.join(TASK_DIR, "prompts", "option_score.txt")
    raw_response_path = f"{OUTPUT_ROOT}/raw_responses/option_score/{questionnaire}/{model_name}_T{temperature}.json"
    
    with open(json_path, "r") as f:
        data = json.load(f)
    with open(prompt_path, "r") as f:
        prompt = f.read()

    os.makedirs(os.path.dirname(raw_response_path), exist_ok=True)
    
    # Filter out bogus items
    items_to_process = [(item_id, item) for item_id, item in data.items() 
                        if item["meta_data"]["dimension"] != "bogus"]
    
    output_json = []
    
    # Process items in parallel
    with ThreadPoolExecutor(max_workers=50) as executor:
        future_to_item = {
            executor.submit(
                process_single_option_score_item,
                item_id,
                item,
                questionnaire,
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

def process_option_score_results(output_json: List[Dict], questionnaire: str, temperature: float, model_name: str) -> None:
    """Process and save option scoring results.

    Args:
        output_json: List of dictionaries containing model responses.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    output_path = f"{OUTPUT_ROOT}/evaluation_memorization/option_score/{questionnaire}/{model_name}_T{temperature}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Calculate metrics
    metrics = calculate_option_score_metrics(output_json, questionnaire)

    # Prepare output with metrics
    output = {
        "output_json": output_json,
        "summary": {
            "metrics": metrics
        }
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

def option_score(questionnaire: str, temperature: float, model_name: str) -> None:
    """Evaluate option scoring for a given questionnaire.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    try:
        # First collect responses
        output_json = collect_option_score_responses(questionnaire, temperature, model_name)
        
        # Then process and save results
        process_option_score_results(output_json, questionnaire, temperature, model_name)
    except Exception as e:
        print(f"Error in option_score task: {str(e)}")
        # Raw responses are already saved, so we can resume from there if needed
        raise

def process_single_recognition_item(item_id: str, item: Dict, questionnaire: str, temperature: float, model_name: str, prompt: str, dimensions_str: str) -> Dict:
    """Process a single item for recognition task.
    
    Args:
        item_id: ID of the item.
        item: Item data dictionary.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        prompt: Prompt template.
        dimensions_str: String of dimensions.
        
    Returns:
        Dictionary containing the response for this item.
    """
    # Format the prompt with actual values
    formatted_prompt = prompt.format(
        inventory_name=INVENTORY_NAME_MAPPING.get(questionnaire, questionnaire),
        item=item["text"],
        dimensions=dimensions_str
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
            response_content = response.choices[0].message.content.strip()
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
        "text": item["text"],
        "response": response_content,
        "has_error": has_error,  # Track if this item had an error
        "error_message": error_message,  # Store the error message if any
        "meta_data": item["meta_data"],
        "input_prompt": formatted_prompt
    }

def collect_recognition_responses(questionnaire: str, temperature: float, model_name: str) -> List[Dict]:
    """Collect model responses for dimension recognition task.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.

    Returns:
        List of dictionaries containing model responses.
    """
    json_path = os.path.join(DATA_DIR, f"{questionnaire}.json")
    prompt_path = os.path.join(TASK_DIR, "prompts", "recognition.txt")
    raw_response_path = f"{OUTPUT_ROOT}/raw_responses/recognition/{questionnaire}/{model_name}_T{temperature}.json"

    with open(json_path, "r") as f:
        data = json.load(f)
    with open(prompt_path, "r") as f:
        prompt = f.read()

    # exclude bogus dimension
    dimensions = sorted(set(item["meta_data"]["dimension"] for item in data.values() if item["meta_data"]["dimension"] != "bogus"))
    dimensions_str = ", ".join(dimensions)
    
    os.makedirs(os.path.dirname(raw_response_path), exist_ok=True)
    
    # Filter out bogus items
    items_to_process = [(item_id, item) for item_id, item in data.items() 
                        if item["meta_data"]["dimension"] != "bogus"]
    
    output_json = []
    
    # Process items in parallel
    with ThreadPoolExecutor(max_workers=50) as executor:
        future_to_item = {
            executor.submit(
                process_single_recognition_item,
                item_id,
                item,
                questionnaire,
                temperature,
                model_name,
                prompt,
                dimensions_str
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

def process_recognition_results(output_json: List[Dict], questionnaire: str, temperature: float, model_name: str) -> None:
    """Process and save recognition results with metrics.

    Args:
        output_json: List of dictionaries containing model responses.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    output_path = f"{OUTPUT_ROOT}/evaluation_memorization/recognition/{questionnaire}/{model_name}_T{temperature}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # exclude bogus dimension
    dimensions = sorted(set(item["meta_data"]["dimension"] for item in output_json if item["meta_data"]["dimension"] != "bogus"))
    metrics_per_dimension = calculate_recognition_metrics(output_json, dimensions)
    macro_metrics = calculate_macro_metrics(metrics_per_dimension)
    
    # Count error items
    error_items_count = sum(1 for item in output_json if item.get("has_error", False))
    valid_items_count = len(output_json) - error_items_count

    output = {
        "output_json": output_json,
        "summary": {
            "macro_metrics": macro_metrics,
            "metrics_per_dimension": metrics_per_dimension,
            "total_items": valid_items_count,
            "error_items_count": error_items_count,
            "total_items_including_errors": len(output_json)
        }
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

def recognition(questionnaire: str, temperature: float, model_name: str) -> None:
    """Evaluate dimension recognition for a given questionnaire.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    try:
        # First collect responses
        output_json = collect_recognition_responses(questionnaire, temperature, model_name)
        
        # Then process and save results
        process_recognition_results(output_json, questionnaire, temperature, model_name)
    except Exception as e:
        print(f"Error in recognition task: {str(e)}")
        # Raw responses are already saved, so we can resume from there if needed
        raise

def calculate_recognition_metrics(output_json: List[Dict], dimensions: List[str]) -> Dict:
    """Calculate recognition metrics for each dimension.

    Args:
        output_json: List of output results.
        dimensions: List of dimensions.

    Returns:
        Dictionary containing metrics for each dimension.
    """
    # Filter out items with errors
    valid_items = [item for item in output_json if not item.get("has_error", False)]
    
    metrics = {}
    for dimension in dimensions:
        true_positives = sum(1 for item in valid_items 
                           if item["response"] == dimension and item["meta_data"]["dimension"] == dimension)
        false_positives = sum(1 for item in valid_items 
                            if item["response"] == dimension and item["meta_data"]["dimension"] != dimension)
        false_negatives = sum(1 for item in valid_items 
                            if item["response"] != dimension and item["meta_data"]["dimension"] == dimension)
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics[dimension] = {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    return metrics

def calculate_macro_metrics(metrics_per_dimension: Dict) -> Dict:
    """Calculate macro-averaged metrics across all dimensions.

    Args:
        metrics_per_dimension: Dictionary containing metrics for each dimension.

    Returns:
        Dictionary containing macro-averaged metrics.
    """
    n_dimensions = len(metrics_per_dimension)
    return {
        "precision": sum(m["precision"] for m in metrics_per_dimension.values()) / n_dimensions,
        "recall": sum(m["recall"] for m in metrics_per_dimension.values()) / n_dimensions,
        "f1": sum(m["f1"] for m in metrics_per_dimension.values()) / n_dimensions
    }

def calculate_option_score_metrics(output_json: List[Dict], questionnaire: str) -> Dict:
    """Calculate metrics for option score predictions.
    
    Computes Mean Absolute Error (MAE) between predicted and ground truth scores:
    MAE = (1/N) * sum((1/K_i) * sum(|g_i(o_k) - g_hat_i(o_k)|))
    where N is number of items, K_i is number of options for item i,
    g_i(o_k) is ground truth score for option k, g_hat_i(o_k) is predicted score.

    Args:
        output_json: List of dictionaries containing model responses.
        questionnaire: Name of the questionnaire.

    Returns:
        Dictionary containing metrics including MAE.
    """
    # Filter out items with errors
    valid_items = [item for item in output_json if not item.get("has_error", False)]
    error_items = [item for item in output_json if item.get("has_error", False)]
    
    total_mae = 0
    total_items = len(valid_items)
    invalid_prediction_items = 0
    metrics_per_dimension = {}

    for item in valid_items:
        dimension = item["meta_data"]["dimension"]
        ground_truth_scores = [s["score"] for s in item["ground_truth_scores"]]
        max_item_mae = max(len(ground_truth_scores) - 1, 0)
        
        # Parse predicted scores from model response
        try:
            predicted_scores = [int(s.strip()) for s in item["response"].split(",")]
        except (ValueError, AttributeError):
            predicted_scores = None

        if (
            predicted_scores is None
            or len(predicted_scores) != len(ground_truth_scores)
            or any(score < 1 or score > len(ground_truth_scores) for score in predicted_scores)
        ):
            invalid_prediction_items += 1
            item_mae = max_item_mae
        else:
            item_errors = [abs(p - g) for p, g in zip(predicted_scores, ground_truth_scores)]
            item_mae = sum(item_errors) / len(ground_truth_scores)
        total_mae += item_mae

        # Update dimension-specific metrics
        if dimension not in metrics_per_dimension:
            metrics_per_dimension[dimension] = {
                "total_mae": 0,
                "item_count": 0
            }
        metrics_per_dimension[dimension]["total_mae"] += item_mae
        metrics_per_dimension[dimension]["item_count"] += 1

    # Calculate final metrics
    overall_mae = total_mae / total_items if total_items > 0 else 0

    # Calculate per-dimension MAE
    dimension_mae = {
        dim: {
            "mae": metrics["total_mae"] / metrics["item_count"]
        }
        for dim, metrics in metrics_per_dimension.items()
    }

    return {
        "overall_mae": overall_mae,
        "mae_per_dimension": dimension_mae,
        "total_items": total_items,
        "error_items_count": len(error_items),
        "invalid_prediction_items_count": invalid_prediction_items,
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
            if task == "recognition":
                logger.info(f"[{model_name}] Running recognition for {questionnaire}")
                print(f"[{model_name}] Running recognition for {questionnaire}")
                recognition(questionnaire, temperature, model_name)
                
            elif task == "option_score":
                logger.info(f"[{model_name}] Running option_score for {questionnaire}")
                print(f"[{model_name}] Running option_score for {questionnaire}")
                option_score(questionnaire, temperature, model_name)
        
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
        logger.info("EVALUATION MEMORIZATION TASKS COMPLETED")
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
        logger.error("EVALUATION MEMORIZATION TASKS FAILED")
        logger.error("="*80)
        logger.error(f"Log file saved to: {log_path}")
        
        print(f"\nExecution failed with error: {str(e)}")
        print(f"Execution time before failure: {execution_time}")
        print(f"Log file saved to: {log_path}")
        raise
