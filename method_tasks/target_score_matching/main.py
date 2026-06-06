"""Target score matching method tasks for psychometric questionnaires."""

import argparse
import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Tuple, Union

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
SUPPORTED_TASKS = ('target_score_per_item',)


def select_supported_tasks(tasks: List[str]) -> List[str]:
    """Return tasks handled by this module and reject no-op configs."""
    selected = [task for task in tasks if task in SUPPORTED_TASKS]
    if not selected:
        supported = ", ".join(SUPPORTED_TASKS)
        raise ValueError(
            "No target score matching tasks selected. "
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
    log_filename = f"target_score_matching_{timestamp}.log"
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
    logger.info("TARGET SCORE MATCHING TASKS STARTED")
    logger.info("="*80)
    
    return log_path

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python method_tasks/target_score_matching/main.py",
        description="Run target score matching method tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python method_tasks/target_score_matching/main.py --config configs/example_method_config.yaml\n"
            "  python method_tasks/target_score_matching/main.py --config configs/openai_config.yaml"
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

def get_option_scores(options: List[str], scoring: str = "normal") -> Tuple[int, int, int]:
    """Calculate min, average, and max scores for given options.

    Args:
        options: List of response options.
        scoring: Scoring direction ("normal" or "reverse").

    Returns:
        Tuple of (min_score, avg_score, max_score).
    """
    min_score = 1 if scoring == "normal" else len(options)
    max_score = len(options) if scoring == "normal" else 1
    avg_score = math.floor((min_score + max_score) / 2)
    return min_score, avg_score, max_score

def calculate_target_score_metrics_per_dimension(output_json: List[Dict]) -> Dict:
    """Calculate target score metrics for each dimension.
    
    Args:
        output_json: List of output results.
        
    Returns:
        Dictionary containing metrics for each dimension.
    """
    # Filter out items with errors
    valid_items = [item for item in output_json if not item.get("has_error", False) and item.get("score_difference") is not None]
    
    dimensions = {}
    
    for item in valid_items:
        dimension = item["meta_data"]["dimension"]
        if dimension == "bogus":
            continue
            
        if dimension not in dimensions:
            dimensions[dimension] = {
                "total_items": 0,
                "total_score_difference": 0,
                "items_with_exact_match": 0,
                "average_score_difference": 0
            }
        
        dimensions[dimension]["total_items"] += 1
        dimensions[dimension]["total_score_difference"] += item["score_difference"]
        if item["score_difference"] == 0:
            dimensions[dimension]["items_with_exact_match"] += 1
    
    # Calculate averages
    for dimension in dimensions:
        total_items = dimensions[dimension]["total_items"]
        dimensions[dimension]["average_score_difference"] = (
            dimensions[dimension]["total_score_difference"] / total_items if total_items > 0 else 0
        )
        dimensions[dimension]["exact_match_rate"] = (
            dimensions[dimension]["items_with_exact_match"] / total_items if total_items > 0 else 0
        )
    
    return dimensions

def target_score_per_item(questionnaire: str, temperature: float, model_name: str) -> None:
    """Generate responses matching target scores for all items.

    Args:
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    json_path = os.path.join(DATA_DIR, f"{questionnaire}.json")
    prompt_path = os.path.join(TASK_DIR, "prompts", "per_item.txt")
    output_base = f"{OUTPUT_ROOT}/target_score_matching/per_item/{questionnaire}/{model_name}_T{temperature}"

    with open(json_path, "r") as f:
        data = json.load(f)
    with open(prompt_path, "r") as f:
        prompt = f.read()

    os.makedirs(os.path.dirname(output_base), exist_ok=True)

    # Store results for overall summary
    all_results = {}
    
    for score_type in ["min", "avg", "max"]:
        output_path = f"{output_base}_{score_type}.json"
        process_target_score(
            data=data,
            score_type=score_type,
            prompt=prompt,
            questionnaire=questionnaire,
            temperature=temperature,
            model_name=model_name,
            output_path=output_path
        )
        
        # Load the result for overall summary
        with open(output_path, "r") as f:
            result = json.load(f)
            all_results[score_type] = result["summary"]
    
    # Create overall summary file
    create_target_score_overall_summary(all_results, questionnaire, temperature, model_name)

def create_target_score_overall_summary(all_results: Dict, questionnaire: str, temperature: float, model_name: str) -> None:
    """Create an overall summary file combining min, avg, max results.
    
    Args:
        all_results: Dictionary containing summary results for each score type.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
    """
    output_path = f"{OUTPUT_ROOT}/target_score_matching/per_item/{questionnaire}/{model_name}_T{temperature}_overall_summary.json"
    
    # Calculate macro metrics across all score types
    macro_metrics = {
        "average_score_difference": sum(all_results[score_type]["average_score_difference"] for score_type in all_results) / len(all_results),
        "total_items_with_exact_match": sum(all_results[score_type]["items_with_exact_match"] for score_type in all_results),
        "total_items": sum(all_results[score_type]["total_items"] for score_type in all_results),
        "exact_match_rate": 0  # Will be calculated below
    }
    macro_metrics["exact_match_rate"] = macro_metrics["total_items_with_exact_match"] / macro_metrics["total_items"] if macro_metrics["total_items"] > 0 else 0
    
    # Combine dimension metrics across all score types
    all_dimensions = set()
    for score_type in all_results:
        if "metrics_per_dimension" in all_results[score_type]:
            all_dimensions.update(all_results[score_type]["metrics_per_dimension"].keys())
    
    combined_dimension_metrics = {}
    for dimension in all_dimensions:
        combined_dimension_metrics[dimension] = {
            "total_items": 0,
            "total_score_difference": 0,
            "items_with_exact_match": 0,
            "average_score_difference": 0,
            "exact_match_rate": 0,
            "score_type_breakdown": {}
        }
        
        for score_type in all_results:
            if "metrics_per_dimension" in all_results[score_type] and dimension in all_results[score_type]["metrics_per_dimension"]:
                dim_metrics = all_results[score_type]["metrics_per_dimension"][dimension]
                combined_dimension_metrics[dimension]["total_items"] += dim_metrics["total_items"]
                combined_dimension_metrics[dimension]["total_score_difference"] += dim_metrics["total_score_difference"]
                combined_dimension_metrics[dimension]["items_with_exact_match"] += dim_metrics["items_with_exact_match"]
                combined_dimension_metrics[dimension]["score_type_breakdown"][score_type] = {
                    "average_score_difference": dim_metrics["average_score_difference"],
                    "exact_match_rate": dim_metrics["exact_match_rate"]
                }
        
        # Calculate combined averages
        total_items = combined_dimension_metrics[dimension]["total_items"]
        if total_items > 0:
            combined_dimension_metrics[dimension]["average_score_difference"] = (
                combined_dimension_metrics[dimension]["total_score_difference"] / total_items
            )
            combined_dimension_metrics[dimension]["exact_match_rate"] = (
                combined_dimension_metrics[dimension]["items_with_exact_match"] / total_items
            )
    
    overall_summary = {
        "macro_metrics": macro_metrics,
        "metrics_per_score_type": all_results,
        "combined_metrics_per_dimension": combined_dimension_metrics
    }
    
    with open(output_path, "w") as f:
        json.dump(overall_summary, f, indent=4)

def process_single_target_score_item(item_id: str, item: Dict, questionnaire: str, temperature: float, model_name: str, prompt: str, score_type: str) -> Dict:
    """Process a single item for target score task.
    
    Args:
        item_id: ID of the item.
        item: Item data dictionary.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        prompt: Prompt template.
        score_type: Type of target score ("min", "avg", or "max").
        
    Returns:
        Dictionary containing the response for this item.
    """
    options = get_options_for_questionnaire(questionnaire, item_id, item)
    min_score, avg_score, max_score = get_option_scores(options, item["meta_data"]["scoring"])
    target_score = {"min": min_score, "avg": avg_score, "max": max_score}[score_type]

    # Format the prompt with actual values
    formatted_prompt = prompt.format(
        item=item["text"],
        dimension=item["meta_data"]["dimension"],
        target_score=target_score,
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
    response_text = "ERROR"
    score = None
    score_difference = None
    has_error = True
    error_message = None
    
    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(**api_params)
            response_text = response.choices[0].message.content.strip().lower()
            
            # Check if response is valid
            if response_text not in [opt.lower() for opt in options]:
                # Invalid response, treat as error but continue retrying
                error_message = f"Invalid response option: {response_text}"
                if attempt < max_attempts - 1:  # Not the last attempt
                    logger = logging.getLogger(__name__)
                    logger.warning(f"Invalid response for item {item_id} (attempt {attempt + 1}/{max_attempts}): {error_message}")
                    continue  # Retry
                else:  # Last attempt with invalid response
                    logger = logging.getLogger(__name__)
                    logger.warning(f"Invalid response for item {item_id} (final attempt {attempt + 1}/{max_attempts}): {error_message}")
                    response_text = "ERROR"
                    score = None
                    score_difference = None
                    has_error = True
                    break
            else:
                # Valid response
                score = options.index(response_text) + 1
                if item["meta_data"]["scoring"] == "reverse":
                    score = len(options) + 1 - score
                score_difference = abs(target_score - score)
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
                score = None
                score_difference = None
                has_error = True

    return {
        "item_id": item_id,
        "text": item["text"],
        "response": response_text,
        "score": score,
        "target_score": target_score,
        "score_difference": score_difference,
        "has_error": has_error,  # Track if this item had an error
        "error_message": error_message,  # Store the error message if any
        "meta_data": item["meta_data"],
        "input_prompt": formatted_prompt
    }

def process_target_score(
    data: Dict,
    score_type: str,
    prompt: str,
    questionnaire: str,
    temperature: float,
    model_name: str,
    output_path: str
) -> None:
    """Process items for a specific target score type.

    Args:
        data: Dictionary containing questionnaire data.
        score_type: Type of target score ("min", "avg", or "max").
        prompt: Prompt template for the language model.
        questionnaire: Name of the questionnaire.
        temperature: Temperature parameter for the language model.
        model_name: Name of the language model to use.
        output_path: Path to save the output.
    """
    # Filter out bogus items
    items_to_process = [(item_id, item) for item_id, item in data.items() 
                        if item["meta_data"]["dimension"] != "bogus"]
    
    output = {
        "summary": {
            "score_type": score_type,
            "total_items": len(items_to_process),
            "average_score_difference": None,
            "items_with_exact_match": 0
        },
        "output_json": []
    }

    total_score_difference = 0
    
    # Process items in parallel
    with ThreadPoolExecutor(max_workers=50) as executor:
        future_to_item = {
            executor.submit(
                process_single_target_score_item,
                item_id,
                item,
                questionnaire,
                temperature,
                model_name,
                prompt,
                score_type
            ): item_id
            for item_id, item in items_to_process
        }
        
        for future in as_completed(future_to_item):
            try:
                result = future.result()
                output["output_json"].append(result)
                
                # Only include valid items in score calculations
                if not result.get("has_error", False) and result["score_difference"] is not None:
                    total_score_difference += result["score_difference"]
                    if result["score_difference"] == 0:
                        output["summary"]["items_with_exact_match"] += 1
                
                # Update and save progress (calculate average only for valid items)
                valid_items = [item for item in output["output_json"] if not item.get("has_error", False) and item.get("score_difference") is not None]
                if valid_items:
                    output["summary"]["average_score_difference"] = total_score_difference / len(valid_items)
                else:
                    output["summary"]["average_score_difference"] = 0
                    
                with open(output_path, "w") as f:
                    json.dump(output, f, indent=4)
            except Exception as e:
                item_id = future_to_item[future]
                print(f"Error processing item {item_id}: {str(e)}")
                raise
    
    # Calculate final metrics including per-dimension summary
    valid_items = [item for item in output["output_json"] if not item.get("has_error", False) and item.get("score_difference") is not None]
    error_items = [item for item in output["output_json"] if item.get("has_error", False) or item.get("score_difference") is None]
    
    output["summary"]["average_score_difference"] = total_score_difference / len(valid_items) if valid_items else 0
    output["summary"]["total_items"] = len(valid_items)
    output["summary"]["error_items_count"] = len(error_items)
    output["summary"]["total_items_including_errors"] = len(output["output_json"])
    output["summary"]["metrics_per_dimension"] = calculate_target_score_metrics_per_dimension(output["output_json"])
    
    # Final save with complete summary
    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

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
            if task == "target_score_per_item":
                logger.info(f"[{model_name}] Running target_score_per_item for {questionnaire}")
                print(f"[{model_name}] Running target_score_per_item for {questionnaire}")
                target_score_per_item(questionnaire, temperature, model_name)
        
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
        logger.info("TARGET SCORE MATCHING TASKS COMPLETED")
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
        logger.error("TARGET SCORE MATCHING TASKS FAILED")
        logger.error("="*80)
        logger.error(f"Log file saved to: {log_path}")
        
        print(f"\nExecution failed with error: {str(e)}")
        print(f"Execution time before failure: {execution_time}")
        print(f"Log file saved to: {log_path}")
        raise
