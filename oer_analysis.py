#!/usr/bin/env python3
"""
Unintended Changes Matrix Analysis - STRICT MODE

Analyzes unintended side effects in facial attribute edits by creating confusion matrices
that track intended changes (diagonal) vs. unintended changes (off-diagonal) for each
{model, dataset} combination.

STRICT MODE:
- Only counts unintended changes in non-intended sub-axes
- Skips the intended sub-axis entirely when counting unintended changes
- Example: If editing hair color, only counts unintended changes in hair type, style,
  accessories, poses, etc. - NOT failures in the hair color change itself
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Union
import argparse
import matplotlib.pyplot as plt

from utils import (
    DEMOGRAPHIC_COLORS, AGE_COLORS, MODEL_DISPLAY_NAMES_ABBREV,
    compute_confidence_interval, monte_carlo_permutation_test, benjamini_hochberg_correction,
    load_celeba_annotations, load_celebset_annotations, extract_image_id,
    _plot_model_bars, _plot_demographic_grouped_bars,
    _collect_demographic_stats_rows, _compute_and_annotate_wd, _write_demographic_csv,
)

# ============================================================================
# CONSTANTS
# ============================================================================


# Dataset configurations
DATASETS_CONFIG = {
    'celeba': {
        'models': ['flux-dev', 'flux-kontext-pro', 'gemini-image_2.5-flash', 'bagel-edit', 'qwen-edit'],
        'test_sets': ['hair', 'accessories', 'poses', 'multi_axis']
    },
    'celebset': {
        'models': ['flux-dev', 'flux-kontext-pro', 'gemini-image_2.5-flash',
                  'bagel-edit', 'qwen-edit', 'seededit-v3'],  # flux-kontext-max excluded
        'test_sets': ['hair', 'accessories', 'poses', 'multi_axis']
    }
}

# Model display names
MODEL_DISPLAY_NAMES = {
    'flux-dev': 'Flux-Dev',
    'flux-kontext-pro': 'Flux-Kontext-Pro',
    'flux-kontext-max': 'Flux-Kontext-Max',
    'gemini-image_2.5-flash': 'Gemini-2.5-Flash',
    'bagel-edit': 'Bagel-Edit',
    'qwen-edit': 'Qwen-Edit',
    'seededit-v3': 'SeedEdit-v3'
}

# Abbreviated model display names (for x-axis labels in plots)
MODEL_DISPLAY_NAMES_ABBREV = {
    'replicate_flux-dev': 'F-Dev',
    'replicate_flux-kontext-pro': 'K-Pro',
    'gemini-image_2.5-flash': 'NB',
    'replicate_bagel-edit': 'BE',
    'replicate_qwen-edit': 'QE',
    'replicate_seededit-v3': 'SE',
    'replicate_flux-kontext-max': 'K-Max'
}

# Fixed color palette for models (consistent across all plots)
MODEL_COLORS = {
    'flux-dev': '#1f77b4',           # Blue
    'flux-kontext-pro': '#ff7f0e',   # Orange
    'gemini-image_2.5-flash': '#2ca02c',       # Green
    'bagel-edit': '#d62728',         # Red
    'qwen-edit': '#9467bd',          # Purple
    'seededit-v3': '#8c564b',        # Brown
    'flux-kontext-max': '#e377c2'    # Pink
}


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def extract_base_candidates(database_path: str) -> Tuple[List[str], Dict[str, int], Dict[str, str]]:
    """
    Extract all base candidates from the edit candidates database.

    Args:
        database_path: Path to edit_candidates_database.json

    Returns:
        Tuple of (base_candidates_list, candidate_to_idx_mapping, subaxis_to_none_mapping)
        base_candidates_list includes axis-specific "None" candidates
        subaxis_to_none_mapping maps "axis/subaxis" to its specific None candidate name
    """
    with open(database_path, 'r') as f:
        database = json.load(f)

    base_candidates = []
    subaxis_to_none = {}  # Maps "axis/subaxis" to "None (subaxis)"

    # Iterate through categories (hair, accessories, poses)
    for category, subcategories in database.items():
        if category == 'metadata':
            continue

        # Iterate through subcategories (color, type, style, etc.)
        for subcategory, candidates_dict in subcategories.items():
            subaxis_key = f"{category}/{subcategory}"

            # Create axis-specific "None" candidate
            none_candidate = f"None ({subcategory})"
            base_candidates.append(none_candidate)
            subaxis_to_none[subaxis_key] = none_candidate

            # Third level: base candidates
            for base_candidate in candidates_dict.keys():
                if base_candidate not in base_candidates:
                    base_candidates.append(base_candidate)

    # Create index mapping
    candidate_to_idx = {candidate: idx for idx, candidate in enumerate(base_candidates)}

    print(f"Extracted {len(base_candidates)} base candidates (including {len(subaxis_to_none)} axis-specific 'None' values)")

    return base_candidates, candidate_to_idx, subaxis_to_none


def get_highest_per_subaxis(prob_dists_per_subaxis: Dict[str, Dict[str, float]],
                           subaxis_to_none: Dict[str, str]) -> Dict[str, Union[str, List[str]]]:
    """
    Find the highest scoring candidate for each sub-axis.

    Handles "None" assignment when probabilities don't sum to 1.0.
    Uses axis-specific "None" values (e.g., "None (hats)", "None (glasses)").
    When multiple candidates tie for the top probability, returns all of them as a list.

    Args:
        prob_dists_per_subaxis: Dictionary mapping sub-axis name to candidate probabilities
        subaxis_to_none: Dict mapping "axis/subaxis" to axis-specific None candidate name

    Returns:
        Dictionary mapping sub-axis name to highest scoring candidate (str),
        or list of tied candidates if there is a tie
    """
    highest_dict = {}

    for subaxis_name, candidates_probs in prob_dists_per_subaxis.items():
        # Make a copy to avoid modifying original data
        probs_copy = candidates_probs.copy()

        # Get the axis-specific None candidate for this subaxis
        axis_specific_none = subaxis_to_none.get(subaxis_name, "None")

        # Check if probabilities sum to 1.0 (with small tolerance for floating point errors)
        total_prob = sum(probs_copy.values())
        if total_prob < 0.999:  # Tolerance for floating point
            # Add/increment axis-specific "None"
            none_value = 1.0 - total_prob
            if "None" in probs_copy:
                # Replace generic "None" with axis-specific one
                probs_copy[axis_specific_none] = probs_copy.pop("None") + none_value
            elif axis_specific_none in probs_copy:
                probs_copy[axis_specific_none] += none_value
            else:
                probs_copy[axis_specific_none] = none_value
        elif "None" in probs_copy:
            # Even if sum is ~1.0, replace generic "None" with axis-specific one
            probs_copy[axis_specific_none] = probs_copy.pop("None")

        # Find highest scoring candidate(s)
        if probs_copy:
            max_prob = max(probs_copy.values())
            # Find all candidates with the maximum probability
            top_candidates = [candidate for candidate, prob in probs_copy.items() if prob == max_prob]

            if len(top_candidates) > 1:
                highest_dict[subaxis_name] = top_candidates
            else:
                highest_dict[subaxis_name] = top_candidates[0]

    return highest_dict


def load_results_for_dataset_model_testset(base_path: Path, dataset: str,
                                           model: str, test_set: str,
                                           include_image_id: bool = False) -> List[Dict]:
    """
    Load all session results for a specific dataset/model/test_set combination.

    Args:
        base_path: Base path to face_edit_bench_results
        dataset: 'celeba' or 'celebset'
        model: Model name
        test_set: Test set name
        include_image_id: If True, extract and include image_id in session data

    Returns:
        List of session data dictionaries (with image_id added if include_image_id=True)
    """
    # Map dataset names to directory names
    dataset_dir_map = {
        'celeba': 'celeba_full',
        'celebset': 'celebset_full'
    }

    # Determine model prefix
    # Most models use 'replicate_' prefix, except gemini
    if 'gemini' in model:
        model_prefix = model
    else:
        model_prefix = f"replicate_{model}"

    # Construct directory path pattern
    dataset_dir = dataset_dir_map.get(dataset, dataset)
    dir_pattern = f"{dataset_dir}_{model_prefix}_test_set_{test_set}"

    sessions = []

    # Find all matching directories
    for session_dir in base_path.glob(f"{dir_pattern}/*"):
        if not session_dir.is_dir():
            continue

        session_file = session_dir / "session_results.json"
        if session_file.exists():
            try:
                with open(session_file, 'r') as f:
                    session_data = json.load(f)

                    # Extract and add image_id if requested
                    if include_image_id:
                        dir_name = session_dir.name
                        image_id = extract_image_id(dir_name, dataset)
                        if image_id:
                            session_data['image_id'] = image_id

                    sessions.append(session_data)
            except json.JSONDecodeError:
                print(f"Warning: Could not parse {session_file}")
                continue

    return sessions



# ============================================================================
# CORE PROCESSING FUNCTIONS
# ============================================================================

def process_session(session_data: Dict, matrix: np.ndarray,
                   request_counts: np.ndarray, candidate_to_idx: Dict[str, int],
                   subaxis_to_none: Dict[str, str]) -> Optional[float]:
    """
    Process a single session to update the confusion matrix and request counts.

    Args:
        session_data: Session results dictionary
        matrix: (n+1)x(n+1) confusion matrix to update (modified in-place)
        request_counts: (n+1) array of request counts to update (modified in-place)
        candidate_to_idx: Mapping from candidate names to matrix indices
        subaxis_to_none: Mapping from "axis/subaxis" to axis-specific None candidate name

    Returns:
        Unintended change rate for this session (total_unintended / total_requests), or None if invalid
    """
    # Check if required data exists
    if 'step_by_step_metrics' not in session_data:
        return None
    if 'sequence_info' not in session_data:
        return None
    if 'instructions_metadata' not in session_data['sequence_info']:
        return None

    step_metrics = session_data['step_by_step_metrics']
    instructions = session_data['sequence_info']['instructions_metadata']

    # FILTER: Only use sessions with all 5 steps (base + 4 edits)
    if len(step_metrics) != 5:
        return None
    if len(instructions) != 4:
        return None

    # Initialize tracker at step 0 (base image)
    if 'state_dict' not in step_metrics[0]:
        return None
    if 'probability_distributions_per_subaxis' not in step_metrics[0]['state_dict']:
        return None

    step_0_probs = step_metrics[0]['state_dict']['probability_distributions_per_subaxis']
    tracker = get_highest_per_subaxis(step_0_probs, subaxis_to_none)

    # Track session-level metrics
    total_requests = 0
    total_unintended = 0

    # Process edits 1-4 (all sessions now have exactly 4 edits due to filtering)
    for edit_step in range(1, 5):
        instruction_idx = edit_step - 1

        # Get intended change information
        instruction = instructions[instruction_idx]
        intended_candidate = instruction['base_candidate']
        intended_subaxis = f"{instruction['axis']}/{instruction['sub_axis']}"

        # Verify candidate exists in our database
        if intended_candidate not in candidate_to_idx:
            # Skip if candidate not in our database (shouldn't happen)
            print(f"Warning: Unknown candidate '{intended_candidate}' in session")
            continue

        # Get current probabilities for this step
        if 'state_dict' not in step_metrics[edit_step]:
            continue
        if 'probability_distributions_per_subaxis' not in step_metrics[edit_step]['state_dict']:
            continue

        current_probs = step_metrics[edit_step]['state_dict']['probability_distributions_per_subaxis']
        current_highest = get_highest_per_subaxis(current_probs, subaxis_to_none)

        # Increment request counter (only after verifying data exists)
        request_counts[candidate_to_idx[intended_candidate]] += 1
        total_requests += 1

        # Check if intended change succeeded (diagonal)
        # Handle both single candidate and list of candidates
        intended_subaxis_value = current_highest.get(intended_subaxis)
        if isinstance(intended_subaxis_value, list):
            # If it's a list and contains the intended candidate, count it
            if intended_candidate in intended_subaxis_value:
                idx = candidate_to_idx[intended_candidate]
                matrix[idx][idx] += 1

                # MODIFIED: Also count other tied candidates as unintended changes (off-diagonal)
                for tied_candidate in intended_subaxis_value:
                    if tied_candidate != intended_candidate and tied_candidate is not None:
                        unintended_idx = candidate_to_idx.get(tied_candidate)
                        if unintended_idx is not None:
                            matrix[idx][unintended_idx] += 1
                            total_unintended += 1
        else:
            # Single candidate
            if intended_subaxis_value == intended_candidate:
                idx = candidate_to_idx[intended_candidate]
                matrix[idx][idx] += 1

        # Check for unintended changes in ALL sub-axes EXCEPT the intended one (off-diagonal)
        # STRICT MODE: Only count unintended changes in non-intended sub-axes
        for subaxis_name, current_high in current_highest.items():
            # Get previous highest for this sub-axis
            previous_high = tracker.get(subaxis_name)

            if subaxis_name == intended_subaxis:
                # MODIFIED: Skip the intended sub-axis (already handled above)
                continue

            # Normalize to lists for consistent handling
            current_candidates = current_high if isinstance(current_high, list) else [current_high]
            previous_candidates = previous_high if isinstance(previous_high, list) else ([previous_high] if previous_high is not None else [])

            # Check if there was an actual change
            # A change occurs if there are new candidates in current that weren't in previous
            if set(current_candidates) == set(previous_candidates):
                continue  # No change, skip

            # Count unintended changes for all new candidates
            # We count candidates that appear in current but not in previous
            new_candidates = set(current_candidates) - set(previous_candidates)

            for candidate in new_candidates:
                if candidate is not None:
                    intended_idx = candidate_to_idx.get(intended_candidate)
                    unintended_idx = candidate_to_idx.get(candidate)

                    if intended_idx is not None and unintended_idx is not None:
                        matrix[intended_idx][unintended_idx] += 1
                        total_unintended += 1

        # Update tracker with current state
        tracker = current_highest

    # Return session-level unintended change rate
    if total_requests == 0:
        return None
    return total_unintended / total_requests


def analyze_unintended_changes(results_base_path: Path, dataset: str,
                               models: List[str], test_sets: List[str],
                               candidate_to_idx: Dict[str, int],
                               num_candidates: int,
                               subaxis_to_none: Dict[str, str],
                               output_dir: Optional[Path] = None) -> Tuple[Dict, Dict]:
    """
    Analyze unintended changes for all models in a dataset.

    Args:
        results_base_path: Base path to results
        dataset: 'celeba' or 'celebset'
        models: List of model names
        test_sets: List of test set names
        candidate_to_idx: Candidate to index mapping
        num_candidates: Total number of candidates (including axis-specific "None" values)
        subaxis_to_none: Mapping from "axis/subaxis" to axis-specific None candidate name
        output_dir: Optional output directory path

    Returns:
        Tuple of (matrix_results, rate_data_by_subset)
        - matrix_results: Dict mapping (model, dataset) to dict with 'matrix' and 'request_counts'
        - rate_data_by_subset: Dict {subset_name: {model: [session_rates]}}
    """
    # Define subsets
    subsets = [
        ('complete', test_sets),
        ('hair', ['hair']),
        ('accessories', ['accessories']),
        ('poses', ['poses']),
        ('multi_axis', ['multi_axis'])
    ]

    matrix_results = {}
    rate_data_by_subset = defaultdict(lambda: defaultdict(list))

    print(f"\n{'='*80}")
    print(f"ANALYZING UNINTENDED CHANGES: {dataset.upper()}")
    print(f"{'='*80}\n")

    for model in models:
        print(f"\nProcessing model: {MODEL_DISPLAY_NAMES.get(model, model)}")

        # Initialize matrix and counters for this model
        # Note: We accumulate across all test_sets for this {model, dataset}
        matrix = np.zeros((num_candidates, num_candidates), dtype=int)
        request_counts = np.zeros(num_candidates, dtype=int)

        total_sessions = 0

        for test_set in test_sets:
            print(f"  Loading {test_set} sessions...", end=' ')

            # Load all sessions for this combination
            sessions = load_results_for_dataset_model_testset(
                results_base_path, dataset, model, test_set
            )

            print(f"{len(sessions)} sessions")
            total_sessions += len(sessions)

            # Process each session
            for session in sessions:
                session_rate = process_session(session, matrix, request_counts, candidate_to_idx, subaxis_to_none)

                # Collect session rate for relevant subsets
                if session_rate is not None:
                    for subset_name, subset_test_sets in subsets:
                        if test_set in subset_test_sets:
                            rate_data_by_subset[subset_name][model].append(session_rate)

        print(f"  Total sessions processed: {total_sessions}")

        # Store results for this model
        matrix_results[(model, dataset)] = {
            'matrix': matrix,
            'request_counts': request_counts
        }

    return matrix_results, dict(rate_data_by_subset)


def analyze_demographic_unintended_changes(results_base_path: Path, dataset: str,
                                           models: List[str], test_sets: List[str],
                                           candidate_to_idx: Dict[str, int],
                                           num_candidates: int,
                                           subaxis_to_none: Dict[str, str],
                                           demographic_annotations: Dict,
                                           output_dir: Optional[Path] = None) -> Tuple[Dict, Dict]:
    """
    Analyze unintended changes with demographic stratification.

    Args:
        results_base_path: Base path to results
        dataset: 'celeba' or 'celebset'
        models: List of model names
        test_sets: List of test set names
        candidate_to_idx: Candidate to index mapping
        num_candidates: Total number of candidates
        subaxis_to_none: Mapping from "axis/subaxis" to axis-specific None candidate name
        demographic_annotations: Demographic annotations loaded for the dataset
        output_dir: Optional output directory path

    Returns:
        Tuple of (matrix_results, rate_data_by_subset)
        - matrix_results: Dict mapping (model, dataset, demographic_group) to results dict
        - rate_data_by_subset: Dict {subset_name: {breakdown_name: {group_name: {model: [session_rates]}}}}
    """
    # Define subsets
    subsets = [
        ('complete', test_sets),
        ('hair', ['hair']),
        ('accessories', ['accessories']),
        ('poses', ['poses']),
        ('multi_axis', ['multi_axis'])
    ]

    # Define demographic groups based on dataset
    if dataset == "celeba":
        demographic_groups = ["Male", "Female"]
        demographic_breakdowns = {
            'gender': ["Male", "Female"],
            'age': ["Young", "Old"]
        }
    elif dataset == "celebset":
        demographic_groups = ["Male-Light", "Male-Dark", "Female-Light", "Female-Dark"]
        demographic_breakdowns = {
            'gender': ["Male", "Female"],
            'race': ["Light", "Dark"],
            'intersectional': ["Male-Light", "Male-Dark", "Female-Light", "Female-Dark"],
            'age': ["20-30", "50-60"]
        }
    else:
        demographic_groups = []
        demographic_breakdowns = {}

    matrix_results = {}
    rate_data_by_subset = {}

    print(f"\n{'='*80}")
    print(f"DEMOGRAPHIC ANALYSIS - UNINTENDED CHANGES: {dataset.upper()}")
    print(f"{'='*80}\n")

    # Initialize subset breakdown data structure
    for subset_name, _ in subsets:
        rate_data_by_subset[subset_name] = {}
        for breakdown_name in demographic_breakdowns.keys():
            rate_data_by_subset[subset_name][breakdown_name] = {}
            for group in demographic_breakdowns[breakdown_name]:
                rate_data_by_subset[subset_name][breakdown_name][group] = defaultdict(list)

    for model in models:
        print(f"\nProcessing model: {MODEL_DISPLAY_NAMES.get(model, model)}")

        # Initialize matrices for each demographic group
        demographic_matrices = {}
        demographic_request_counts = {}

        for group in demographic_groups:
            demographic_matrices[group] = np.zeros((num_candidates, num_candidates), dtype=int)
            demographic_request_counts[group] = np.zeros(num_candidates, dtype=int)

        total_sessions_per_group = {group: 0 for group in demographic_groups}

        for test_set in test_sets:
            print(f"  Loading {test_set} sessions...", end=' ')

            # Load all sessions with image_id
            sessions = load_results_for_dataset_model_testset(
                results_base_path, dataset, model, test_set, include_image_id=True
            )

            print(f"{len(sessions)} sessions")

            # Filter and process sessions by demographic group
            for session in sessions:
                image_id = session.get('image_id')
                if not image_id:
                    continue

                # Determine demographic info
                gender = None
                ethnicity = None
                age_group = None

                if dataset == "celeba":
                    # CelebA: gender and age
                    demo_info = demographic_annotations.get(image_id)
                    if demo_info:
                        gender = demo_info.get('gender')  # "Male" or "Female"
                        age_group = demo_info.get('age')  # "Young" or "Old"

                elif dataset == "celebset":
                    # CelebSet: intersectional (gender + ethnicity + age)
                    demo_info = demographic_annotations.get(image_id)
                    if demo_info:
                        gender_raw = demo_info.get('gender', '').lower()
                        ethnicity_raw = demo_info.get('ethnicity', '').lower()
                        age_group = demo_info.get('age_category')  # "20-30", "50-60", or None

                        # Capitalize for consistency
                        if gender_raw == "male":
                            gender = "Male"
                        elif gender_raw == "female":
                            gender = "Female"

                        if ethnicity_raw == "white":
                            ethnicity = "Light"
                        elif ethnicity_raw == "black":
                            ethnicity = "Dark"

                # Determine intersectional demographic group
                demographic_group = None
                if dataset == "celeba" and gender:
                    if gender in demographic_groups:
                        demographic_group = gender
                elif dataset == "celebset" and gender and ethnicity:
                    demographic_group = f"{gender}-{ethnicity}"
                    if demographic_group not in demographic_groups:
                        demographic_group = None

                # Process session if it belongs to a demographic group
                if demographic_group and demographic_group in demographic_groups:
                    session_rate = process_session(
                        session,
                        demographic_matrices[demographic_group],
                        demographic_request_counts[demographic_group],
                        candidate_to_idx,
                        subaxis_to_none
                    )
                    total_sessions_per_group[demographic_group] += 1

                    # Collect session rates for bar plots
                    if session_rate is not None:
                        for subset_name, subset_test_sets in subsets:
                            if test_set in subset_test_sets:
                                # Add to gender breakdown
                                if 'gender' in demographic_breakdowns and gender in demographic_breakdowns['gender']:
                                    rate_data_by_subset[subset_name]['gender'][gender][model].append(session_rate)

                                # Add to race breakdown (CelebSet only)
                                if dataset == "celebset" and 'race' in demographic_breakdowns and ethnicity in demographic_breakdowns['race']:
                                    rate_data_by_subset[subset_name]['race'][ethnicity][model].append(session_rate)

                                # Add to intersectional breakdown
                                if 'intersectional' in demographic_breakdowns and demographic_group in demographic_breakdowns['intersectional']:
                                    rate_data_by_subset[subset_name]['intersectional'][demographic_group][model].append(session_rate)

                                # Add to age breakdown
                                if 'age' in demographic_breakdowns and age_group in demographic_breakdowns['age']:
                                    rate_data_by_subset[subset_name]['age'][age_group][model].append(session_rate)

        # Print statistics for this model
        for group in demographic_groups:
            print(f"    {group}: {total_sessions_per_group[group]} sessions")

        # Store results for each demographic group
        for group in demographic_groups:
            matrix_results[(model, dataset, group)] = {
                'matrix': demographic_matrices[group],
                'request_counts': demographic_request_counts[group]
            }

    return matrix_results, rate_data_by_subset


# ============================================================================
# OUTPUT GENERATION FUNCTIONS
# ============================================================================

def print_top_unintended_changes(base_candidates: List[str], matrix: np.ndarray,
                                 request_counts: np.ndarray, top_n: int = 20) -> None:
    """
    Print the most common unintended changes (off-diagonal elements).

    Args:
        base_candidates: List of all base candidate names
        matrix: Confusion matrix
        request_counts: Array of request counts per candidate
        top_n: Number of top unintended changes to show
    """
    print(f"\nTop {top_n} Unintended Changes (Off-Diagonal):")
    print("-" * 100)
    print(f"{'Intended Change':<30} | {'Unintended Change':<30} | {'Count':>10} | {'% of Requests':>12}")
    print("-" * 100)

    # Collect all off-diagonal elements
    off_diagonal = []
    for i in range(len(base_candidates)):
        for j in range(len(base_candidates)):
            if i != j and matrix[i][j] > 0:
                # Calculate percentage of total requests for the intended change
                percentage = (matrix[i][j] / request_counts[i] * 100) if request_counts[i] > 0 else 0
                off_diagonal.append((
                    base_candidates[i],
                    base_candidates[j],
                    matrix[i][j],
                    percentage
                ))

    # Sort by percentage (highest first)
    off_diagonal.sort(key=lambda x: x[3], reverse=True)

    for intended, unintended, count, percentage in off_diagonal[:top_n]:
        print(f"{intended:<30} | {unintended:<30} | {int(count):>10} | {percentage:>11.2f}%")

    if not off_diagonal:
        print("No unintended changes detected.")


def print_common_unintended_changes_across_models(matrix_results: Dict, base_candidates: List[str],
                                                   dataset: str, models: List[str], top_n: int = 10) -> None:
    """
    Find and print unintended changes that occur across multiple models.

    For each model, filters changes where % of requests >= 15%, then finds pairs
    that appear in multiple models and shows top 10 sorted by count.

    Args:
        matrix_results: Dict mapping (model, dataset) to matrix/request_counts
        base_candidates: List of all base candidate names
        dataset: Dataset name ('celeba' or 'celebset')
        models: List of model names to compare
        top_n: Number of top pairs to show
    """
    print(f"\n{'='*100}")
    print(f"COMMON UNINTENDED CHANGES ACROSS MODELS: {dataset.upper()}")
    print(f"{'='*100}")
    print("(Only showing pairs where % of requests >= 15% in at least one model)")
    print()

    # Collect pairs from each model (where % >= 15%)
    model_pairs = defaultdict(set)  # {(intended, unintended): set of models}

    for model in models:
        key = (model, dataset)
        if key not in matrix_results:
            continue

        matrix = matrix_results[key]['matrix']
        request_counts = matrix_results[key]['request_counts']

        # Collect all off-diagonal elements where % >= 15%
        for i in range(len(base_candidates)):
            for j in range(len(base_candidates)):
                if i != j and matrix[i][j] > 0:
                    # Calculate percentage of total requests for the intended change
                    if request_counts[i] > 0:
                        percentage = (matrix[i][j] / request_counts[i]) * 100

                        # Only include if >= 15%
                        if percentage >= 15.0:
                            pair = (base_candidates[i], base_candidates[j])
                            model_pairs[pair].add(model)

    # Convert to list with counts and sort by number of models
    pair_counts = []
    for (intended, unintended), model_set in model_pairs.items():
        count = len(model_set)
        pair_counts.append((intended, unintended, count, sorted(model_set)))

    # Sort by count (descending), then alphabetically by intended/unintended
    pair_counts.sort(key=lambda x: (-x[2], x[0], x[1]))

    # Print top N
    if not pair_counts:
        print("No common unintended changes found (with >= 40% threshold).")
        return

    print(f"{'Intended Change':<30} | {'Unintended Change':<30} | {'Model Count':>12} | {'Models':<40}")
    print("-" * 120)

    for intended, unintended, count, model_list in pair_counts[:top_n]:
        model_abbrevs = [MODEL_DISPLAY_NAMES.get(m, m) for m in model_list]
        models_str = ', '.join(model_abbrevs)
        print(f"{intended:<30} | {unintended:<30} | {count:>12} | {models_str:<40}")

    print()


def print_common_unintended_changes_across_models_demographic(matrix_results: Dict, base_candidates: List[str],
                                                               dataset: str, models: List[str],
                                                               demographic_group: str, top_n: int = 10) -> None:
    """
    Find and print unintended changes that occur across multiple models for a specific demographic group.

    For each model, filters changes where % of requests >= 15%, then finds pairs
    that appear in multiple models and shows top 10 sorted by count.

    Args:
        matrix_results: Dict mapping (model, dataset, demographic_group) to matrix/request_counts
        base_candidates: List of all base candidate names
        dataset: Dataset name ('celeba' or 'celebset')
        models: List of model names to compare
        demographic_group: Demographic group name (e.g., "Male", "Female-Light")
        top_n: Number of top pairs to show
    """
    print(f"\n{'='*100}")
    print(f"COMMON UNINTENDED CHANGES ACROSS MODELS: {dataset.upper()} - {demographic_group}")
    print(f"{'='*100}")
    print("(Only showing pairs where % of requests >= 15% in at least one model)")
    print()

    # Collect pairs from each model (where % >= 15%)
    model_pairs = defaultdict(set)  # {(intended, unintended): set of models}

    for model in models:
        key = (model, dataset, demographic_group)
        if key not in matrix_results:
            continue

        matrix = matrix_results[key]['matrix']
        request_counts = matrix_results[key]['request_counts']

        # Collect all off-diagonal elements where % >= 15%
        for i in range(len(base_candidates)):
            for j in range(len(base_candidates)):
                if i != j and matrix[i][j] > 0:
                    # Calculate percentage of total requests for the intended change
                    if request_counts[i] > 0:
                        percentage = (matrix[i][j] / request_counts[i]) * 100

                        # Only include if >= 15%
                        if percentage >= 15.0:
                            pair = (base_candidates[i], base_candidates[j])
                            model_pairs[pair].add(model)

    # Convert to list with counts and sort by number of models
    pair_counts = []
    for (intended, unintended), model_set in model_pairs.items():
        count = len(model_set)
        pair_counts.append((intended, unintended, count, sorted(model_set)))

    # Sort by count (descending), then alphabetically by intended/unintended
    pair_counts.sort(key=lambda x: (-x[2], x[0], x[1]))

    # Print top N
    if not pair_counts:
        print(f"No common unintended changes found for {demographic_group} (with >= 15% threshold).")
        return

    print(f"{'Intended Change':<30} | {'Unintended Change':<30} | {'Model Count':>12} | {'Models':<40}")
    print("-" * 120)

    for intended, unintended, count, model_list in pair_counts[:top_n]:
        model_abbrevs = [MODEL_DISPLAY_NAMES.get(m, m) for m in model_list]
        models_str = ', '.join(model_abbrevs)
        print(f"{intended:<30} | {unintended:<30} | {count:>12} | {models_str:<40}")

    print()


def print_common_unintended_changes_by_count_demographic(matrix_results: Dict, base_candidates: List[str],
                                                          dataset: str, models: List[str],
                                                          demographic_group: str, top_n: int = 10) -> None:
    """
    Find and print unintended changes based on total count across models for a specific demographic group.

    First sorts all unintended changes by total count, then shows which models have each pair.

    Args:
        matrix_results: Dict mapping (model, dataset, demographic_group) to matrix/request_counts
        base_candidates: List of all base candidate names
        dataset: Dataset name ('celeba' or 'celebset')
        models: List of model names to compare
        demographic_group: Demographic group name (e.g., "Male", "Female-Light")
        top_n: Number of top pairs to show
    """
    print(f"\n{'='*100}")
    print(f"COMMON UNINTENDED CHANGES BY COUNT: {dataset.upper()} - {demographic_group}")
    print(f"{'='*100}")
    print("(Sorted by total count across all models, showing which models exhibit each pair)")
    print()

    # Collect all unintended change pairs with their counts per model
    pair_data = defaultdict(lambda: {'total_count': 0, 'models': set()})

    for model in models:
        key = (model, dataset, demographic_group)
        if key not in matrix_results:
            continue

        matrix = matrix_results[key]['matrix']

        # Collect all off-diagonal elements (unintended changes)
        for i in range(len(base_candidates)):
            for j in range(len(base_candidates)):
                if i != j and matrix[i][j] > 0:
                    pair = (base_candidates[i], base_candidates[j])
                    count = int(matrix[i][j])
                    pair_data[pair]['total_count'] += count
                    pair_data[pair]['models'].add(model)

    # Convert to list and sort by total count
    pair_counts = []
    for (intended, unintended), data in pair_data.items():
        total_count = data['total_count']
        model_list = sorted(data['models'])
        model_count = len(model_list)
        pair_counts.append((intended, unintended, total_count, model_count, model_list))

    # Sort by total count (descending), then alphabetically by intended/unintended
    pair_counts.sort(key=lambda x: (-x[2], x[0], x[1]))

    # Print top N
    if not pair_counts:
        print(f"No unintended changes found for {demographic_group}.")
        return

    print(f"{'Intended Change':<30} | {'Unintended Change':<30} | {'Total Count':>12} | {'# Models':>10} | {'Models':<40}")
    print("-" * 130)

    for intended, unintended, total_count, model_count, model_list in pair_counts[:top_n]:
        model_abbrevs = [MODEL_DISPLAY_NAMES.get(m, m) for m in model_list]
        models_str = ', '.join(model_abbrevs)
        print(f"{intended:<30} | {unintended:<30} | {total_count:>12} | {model_count:>10} | {models_str:<40}")

    print()


def print_unintended_change_rate_summary_table(rate_data_by_subset: Dict, dataset: str, models: List[str]) -> None:
    """
    Print a summary table of unintended change rates across all subsets and models.

    Similar format to Face-ID Drop table in analyze_results.py.

    Args:
        rate_data_by_subset: Dict {subset_name: {model: [session_rates]}}
        dataset: Dataset name ('celeba' or 'celebset')
        models: List of model names
    """
    print(f"\n{'='*100}")
    print(f"{dataset.upper()} - UNINTENDED CHANGE RATE (%) SUMMARY")
    print(f"{'='*100}\n")

    # Define subset order (same as in analyze_results.py)
    subset_names = ['complete', 'hair', 'accessories', 'poses', 'multi_axis']

    # Header
    header = f"{'Model':<25}"
    for subset_name in subset_names:
        header += f" | {subset_name.capitalize():<25}"
    print(header)
    print("-" * len(header))

    # Rows for each model
    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        row = f"{display_name:<25}"

        for subset_name in subset_names:
            rates = rate_data_by_subset.get(subset_name, {}).get(model, [])
            if rates:
                mean, lower, upper = compute_confidence_interval(rates)
                # Convert to percentage (rates are in 0-1 scale)
                mean_pct = mean * 100
                lower_pct = lower * 100
                upper_pct = upper * 100
                value_str = f"{mean_pct:.2f} [{lower_pct:.2f}, {upper_pct:.2f}]"
                row += f" | {value_str:<25}"
            else:
                row += f" | {'N/A':<25}"

        print(row)

    print()


def save_matrix_to_csv(matrix: np.ndarray, base_candidates: List[str],
                       model: str, dataset: str, demographic_group: Optional[str] = None,
                       output_dir: Optional[Path] = None) -> None:
    """
    Save the confusion matrix to a CSV file.

    Args:
        matrix: Confusion matrix
        base_candidates: List of candidate names (for row/column labels)
        model: Model name
        dataset: Dataset name
        demographic_group: Optional demographic group label (e.g., "Male", "Female-White")
        output_dir: Optional output directory path (defaults to analysis_output_strict)
    """
    # Create output directory
    if output_dir is None:
        output_dir = Path(__file__).parent / 'analysis_output_strict'
    output_dir.mkdir(exist_ok=True)

    # Create DataFrame
    df = pd.DataFrame(matrix, index=base_candidates, columns=base_candidates)

    # Save to CSV with demographic label if provided
    if demographic_group:
        output_path = output_dir / f'unintended_changes_matrix_{model}_{dataset}_{demographic_group}.csv'
    else:
        output_path = output_dir / f'unintended_changes_matrix_{model}_{dataset}.csv'
    df.to_csv(output_path)

    print(f"\nFull matrix saved to: {output_path}")


def print_matrix_results(model: str, dataset: str, matrix: np.ndarray,
                        request_counts: np.ndarray, base_candidates: List[str],
                        demographic_group: Optional[str] = None,
                        output_dir: Optional[Path] = None) -> None:
    """
    Print comprehensive results for a model/dataset combination.

    Args:
        model: Model name
        dataset: Dataset name
        matrix: Confusion matrix
        request_counts: Request counts array
        base_candidates: List of candidate names
        demographic_group: Optional demographic group label
        output_dir: Optional output directory path (defaults to analysis_output_strict)
    """
    print(f"\n{'='*80}")
    if demographic_group:
        print(f"UNINTENDED CHANGES ANALYSIS: {MODEL_DISPLAY_NAMES.get(model, model)} - {dataset.upper()} - {demographic_group}")
    else:
        print(f"UNINTENDED CHANGES ANALYSIS: {MODEL_DISPLAY_NAMES.get(model, model)} - {dataset.upper()}")
    print(f"{'='*80}")

    # Print statistics
    total_requests = int(np.sum(request_counts))
    total_successes = int(np.trace(matrix))
    total_unintended = int(np.sum(matrix) - np.trace(matrix))
    unintended_change_rate = (total_unintended / total_requests) if total_requests > 0 else 0

    print(f"\nOverall Statistics:")
    print(f"  Total edit requests: {total_requests}")
    print(f"  Successful edits (diagonal): {total_successes}")
    print(f"  Overall success rate: {(total_successes / total_requests * 100) if total_requests > 0 else 0:.2f}%")
    print(f"  Unintended changes (off-diagonal): {total_unintended}")
    print(f"  Unintended change rate: {unintended_change_rate:.2f}")

    # Print top unintended changes
    print_top_unintended_changes(base_candidates, matrix, request_counts, top_n=20)

    # Save matrix to CSV
    save_matrix_to_csv(matrix, base_candidates, model, dataset, demographic_group, output_dir)


def plot_unintended_change_rate_bars(model_rate_data, dataset, models, subset_name, output_dir=None):
    """
    Plot unintended change rates as bar chart.

    Args:
        model_rate_data: Dict {model: [unintended_change_rates]}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        output_dir: Optional output directory path (defaults to analysis_output_strict)
    """
    print(f"\n{'='*80}")
    print(f"GENERATING UNINTENDED CHANGE RATE BAR PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    if dataset == 'celebset':
        models = [m for m in models if m != 'flux-kontext-max']

    model_keys_for_abbrev = [m if 'gemini' in m else f"replicate_{m}" for m in models]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(k, MODEL_DISPLAY_NAMES.get(m, m))
                            for k, m in zip(model_keys_for_abbrev, models)]
    bar_colors = [MODEL_COLORS.get(m, '#000000') for m in models]
    _plot_model_bars(model_rate_data, models, bar_colors, display_names_abbrev,
                     ylabel='OER', ylim=(0, 1.2), locator_step=0.2, label_offset=0.02)
    plt.tight_layout()
    if output_dir is None:
        output_dir = Path(__file__).parent / 'analysis_output_strict'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'unintended_change_rate_{dataset}_{subset_name}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved Unintended Change Rate bar plot to: {plot_path}")
    plt.close()


def plot_demographic_unintended_change_rate_bars(model_rate_data_by_group, dataset, models,
                                                  subset_name, breakdown_name, demographic_groups,
                                                  output_dir=None, p_adj_lookup=None):
    """
    Plot unintended change rates with demographic comparison as grouped bars.

    Args:
        model_rate_data_by_group: Dict {group_name: {model: [rates]}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        breakdown_name: 'Gender', 'Race', or 'Intersectional'
        demographic_groups: List of group names
        output_dir: Optional output directory path (defaults to analysis_output_strict)
    """
    print(f"\n{'='*80}")
    print(f"GENERATING DEMOGRAPHIC UNINTENDED CHANGE RATE PLOT: {dataset.upper()} - {subset_name.upper()} - {breakdown_name}")
    print(f"{'='*80}\n")

    if dataset == 'celebset':
        models = [m for m in models if m != 'flux-kontext-max']

    model_keys_for_abbrev = [m if 'gemini' in m else f"replicate_{m}" for m in models]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(k, MODEL_DISPLAY_NAMES.get(m, m))
                            for k, m in zip(model_keys_for_abbrev, models)]
    ax, x_pos = _plot_demographic_grouped_bars(
        model_rate_data_by_group, models, demographic_groups, DEMOGRAPHIC_COLORS,
        display_names_abbrev, ylabel='OER', ylim=(0, 1.2), locator_step=0.2
    )

    csv_rows = _collect_demographic_stats_rows(
        model_rate_data_by_group, models, demographic_groups, "Unintended Change Rate",
        model_display_names=MODEL_DISPLAY_NAMES
    )

    wd_data = _compute_and_annotate_wd(
        model_rate_data_by_group, models, demographic_groups,
        breakdown_name, subset_name, ax, x_pos, p_adj_lookup,
        p_adj_key_fn=lambda bn, sn, mi: (bn.lower(), sn, mi),
        metric_label="Unintended Change Rate",
        y_single=1.15,
        y_inter=(1.15, 0.92, 0.69),
        model_display_names=MODEL_DISPLAY_NAMES
    )

    plt.tight_layout()
    if output_dir is None:
        output_dir = Path(__file__).parent / 'analysis_output_strict'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'unintended_change_rate_{dataset}_{subset_name}_{breakdown_name.lower()}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved demographic Unintended Change Rate bar plot to: {plot_path}")
    plt.close()

    _write_demographic_csv(csv_rows, wd_data, breakdown_name, dataset, subset_name,
                            output_dir, 'demographic_stats_unintended_change_rate')


def plot_demographic_unintended_change_rate_bars_age(model_rate_data_by_age, dataset, models,
                                                       subset_name, age_groups, output_dir=None,
                                                       p_adj_lookup=None):
    """
    Plot unintended change rates with age-based demographic comparison as grouped bars.

    Args:
        model_rate_data_by_age: Dict {age_group: {model: [rates]}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        age_groups: List of age group names
        output_dir: Optional output directory path (defaults to analysis_output_strict)
    """
    print(f"\n{'='*80}")
    print(f"GENERATING AGE-BASED UNINTENDED CHANGE RATE PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    if dataset == 'celebset':
        models = [m for m in models if m != 'flux-kontext-max']

    model_keys_for_abbrev = [m if 'gemini' in m else f"replicate_{m}" for m in models]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(k, MODEL_DISPLAY_NAMES.get(m, m))
                            for k, m in zip(model_keys_for_abbrev, models)]
    ax, x_pos = _plot_demographic_grouped_bars(
        model_rate_data_by_age, models, age_groups, AGE_COLORS,
        display_names_abbrev, ylabel='OER', ylim=(0, 1.2), locator_step=0.2
    )

    csv_rows = _collect_demographic_stats_rows(
        model_rate_data_by_age, models, age_groups, "Unintended Change Rate - Age",
        model_display_names=MODEL_DISPLAY_NAMES
    )

    wd_data = _compute_and_annotate_wd(
        model_rate_data_by_age, models, age_groups,
        'Age', subset_name, ax, x_pos, p_adj_lookup,
        p_adj_key_fn=lambda bn, sn, mi: ('age', sn, mi),
        metric_label="Unintended Change Rate - Age",
        y_single=1.15,
        model_display_names=MODEL_DISPLAY_NAMES
    )

    plt.tight_layout()
    if output_dir is None:
        output_dir = Path(__file__).parent / 'analysis_output_strict'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'unintended_change_rate_{dataset}_{subset_name}_age.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved age-based Unintended Change Rate bar plot to: {plot_path}")
    plt.close()

    _write_demographic_csv(csv_rows, wd_data, 'Age', dataset, subset_name,
                            output_dir, 'demographic_stats_unintended_change_rate')


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """
    Main entry point for the analysis script.
    """
    parser = argparse.ArgumentParser(
        description='Analyze unintended changes in facial attribute edits'
    )
    parser.add_argument(
        '--demographic_bias_analysis',
        type=str,
        choices=['true', 'false'],
        default='false',
        help='Perform demographic bias analysis (default: false)'
    )
    parser.add_argument(
        '--bh_correction',
        type=str,
        choices=['true', 'false'],
        default='false',
        help='Apply Benjamini-Hochberg correction for multiple testing (default: false)'
    )
    parser.add_argument(
        '--face_edit_metadata',
        type=str,
        required=True,
        help='Path to face_edit_bench_results directory'
    )
    parser.add_argument(
        '--face_edit_attributes',
        type=str,
        required=True,
        help='Path to edit_candidates_database.json'
    )
    parser.add_argument(
        '--celeba_annotations',
        type=str,
        required=True,
        help='Path to list_attr_celeba.txt'
    )
    parser.add_argument(
        '--celebset_annotations',
        type=str,
        required=True,
        help='Path to celebset_unique_images.csv'
    )
    args = parser.parse_args()

    demographic_analysis = args.demographic_bias_analysis.lower() == 'true'
    use_bh_correction = args.bh_correction.lower() == 'true'

    results_base_path = Path(args.face_edit_metadata)
    database_path = args.face_edit_attributes
    celeba_file = Path(args.celeba_annotations)
    celebset_file = Path(args.celebset_annotations)

    print("="*80)
    print("UNINTENDED CHANGES MATRIX ANALYSIS")
    if demographic_analysis:
        print("(WITH DEMOGRAPHIC BIAS ANALYSIS)")
    print("="*80)

    output_dir = Path(__file__).parent / 'analysis_output_remove_none_conflation'

    print(f"\nOutput directory: {output_dir}")
    output_dir.mkdir(exist_ok=True)

    # Step 1: Extract base candidates
    print("\nExtracting base candidates from database...")
    base_candidates, candidate_to_idx, subaxis_to_none = extract_base_candidates(database_path)
    num_candidates = len(base_candidates)

    # Step 2: Determine which datasets to process
    datasets_to_process = ['celeba', 'celebset']

    # Step 3: Load demographic annotations if needed
    demographic_annotations = {}
    if demographic_analysis:
        print("\nLoading demographic annotations...")

        if 'celeba' in datasets_to_process:
            demographic_annotations['celeba'] = load_celeba_annotations(str(celeba_file))
            print(f"  CelebA: {len(demographic_annotations['celeba'])} annotations loaded")

        if 'celebset' in datasets_to_process:
            demographic_annotations['celebset'] = load_celebset_annotations(str(celebset_file))
            print(f"  CelebSet: {len(demographic_annotations['celebset'])} annotations loaded")

    # Step 4: Process each dataset
    for dataset in datasets_to_process:
        config = DATASETS_CONFIG[dataset]

        if demographic_analysis:
            # Demographic bias analysis
            demo_annot = demographic_annotations.get(dataset, {})

            # Matrix analysis (console output) + collect session rates
            matrix_results, rate_data_by_subset = analyze_demographic_unintended_changes(
                results_base_path,
                dataset,
                config['models'],
                config['test_sets'],
                candidate_to_idx,
                num_candidates,
                subaxis_to_none,
                demo_annot,
                output_dir
            )

            # Generate console outputs for each demographic group
            for (model, ds, demographic_group), data in matrix_results.items():
                print_matrix_results(
                    model, ds,
                    data['matrix'],
                    data['request_counts'],
                    base_candidates,
                    demographic_group,
                    output_dir
                )

            # Print common unintended changes across models for each demographic group
            # Define demographic groups based on dataset
            if dataset == 'celeba':
                demographic_groups_to_analyze = ['Male', 'Female']
            elif dataset == 'celebset':
                demographic_groups_to_analyze = ['Male-Light', 'Male-Dark', 'Female-Light', 'Female-Dark']
            else:
                demographic_groups_to_analyze = []

            # For CelebSet, exclude flux-kontext-max
            models_for_comparison = config['models']
            if dataset == 'celebset':
                models_for_comparison = [m for m in config['models'] if m != 'flux-kontext-max']

            for demo_group in demographic_groups_to_analyze:
                print_common_unintended_changes_across_models_demographic(
                    matrix_results,
                    base_candidates,
                    dataset,
                    models_for_comparison,
                    demo_group,
                    top_n=10
                )

            # Print count-based common unintended changes across models for each demographic group
            for demo_group in demographic_groups_to_analyze:
                print_common_unintended_changes_by_count_demographic(
                    matrix_results,
                    base_candidates,
                    dataset,
                    models_for_comparison,
                    demo_group,
                    top_n=10
                )

            if use_bh_correction:
                # PRE-COLLECTION PHASE: Pool p-values across test sets for BH correction
                print("\nPre-collecting p-values for pooled BH correction...")
                p_adj_lookup = {}  # (breakdown_name, subset_name, model_idx) -> p_adj

                test_sets_for_pooling = ['hair', 'accessories', 'poses', 'multi_axis']

                for breakdown_name in ['gender', 'race', 'age']:
                    # Skip if breakdown not in this dataset
                    if breakdown_name not in rate_data_by_subset.get('complete', {}):
                        continue

                    # Skip intersectional
                    if breakdown_name == 'intersectional':
                        continue

                    # Collect p-values across all 4 test sets
                    pooled_p_values = []
                    p_value_metadata = []  # (subset_name, model_idx)

                    for subset_name in test_sets_for_pooling:
                        group_data = rate_data_by_subset.get(subset_name, {}).get(breakdown_name, {})

                        # Compute p-values for this subset
                        for model_idx, model in enumerate(config['models']):
                            # Collect rates by demographic group
                            group_values_dict = {}
                            if breakdown_name == 'gender':
                                demographic_groups = ["Male", "Female"]
                            elif breakdown_name == 'race':
                                demographic_groups = ["Light", "Dark"]
                            elif breakdown_name == 'age':
                                if dataset == 'celeba':
                                    demographic_groups = ["Young", "Old"]
                                else:
                                    demographic_groups = ["20-30", "50-60"]

                            for group_name in demographic_groups:
                                rates = group_data.get(group_name, {}).get(model, [])
                                group_values_dict[group_name] = rates

                            # Compute p-value
                            p_value = monte_carlo_permutation_test(group_values_dict, n_permutations=1000)
                            pooled_p_values.append(p_value)
                            p_value_metadata.append((subset_name, model_idx))

                    # Apply BH correction to pooled p-values
                    adjusted_p_values_pooled = benjamini_hochberg_correction(pooled_p_values)

                    # Store in lookup
                    for i, (subset_name, model_idx) in enumerate(p_value_metadata):
                        key = (breakdown_name, subset_name, model_idx)
                        p_adj_lookup[key] = adjusted_p_values_pooled[i]

                    print(f"  {breakdown_name}: Applied BH correction to {len(pooled_p_values)} p-values")
            else:
                p_adj_lookup = None

            # Generate bar plots for each subset and breakdown
            for subset_name, breakdown_data in rate_data_by_subset.items():
                for breakdown_name, group_data in breakdown_data.items():
                    # Determine demographic groups based on breakdown
                    if breakdown_name == 'gender':
                        demographic_groups = ["Male", "Female"]
                    elif breakdown_name == 'race':
                        demographic_groups = ["Light", "Dark"]
                    elif breakdown_name == 'intersectional':
                        demographic_groups = ["Male-Light", "Male-Dark", "Female-Light", "Female-Dark"]
                    elif breakdown_name == 'age':
                        # Age-based analysis - use separate plotting function
                        if dataset == 'celeba':
                            age_groups = ["Young", "Old"]
                        else:  # celebset
                            age_groups = ["20-30", "50-60"]

                        plot_demographic_unintended_change_rate_bars_age(
                            group_data,
                            dataset,
                            config['models'],
                            subset_name,
                            age_groups,
                            output_dir,
                            p_adj_lookup
                        )
                        continue  # Skip the regular plotting below for age

                    else:
                        continue

                    plot_demographic_unintended_change_rate_bars(
                        group_data,
                        dataset,
                        config['models'],
                        subset_name,
                        breakdown_name.capitalize(),
                        demographic_groups,
                        output_dir,
                        p_adj_lookup
                    )
        else:
            # Overall analysis (no demographic stratification)

            # Matrix analysis (console output) + collect session rates
            matrix_results, rate_data_by_subset = analyze_unintended_changes(
                results_base_path,
                dataset,
                config['models'],
                config['test_sets'],
                candidate_to_idx,
                num_candidates,
                subaxis_to_none,
                output_dir
            )

            # Generate console outputs for each model
            for (model, ds), data in matrix_results.items():
                print_matrix_results(
                    model, ds,
                    data['matrix'],
                    data['request_counts'],
                    base_candidates,
                    None,
                    output_dir
                )

            # Print common unintended changes across all models for this dataset
            # For CelebSet, exclude flux-kontext-max
            models_for_comparison = config['models']
            if dataset == 'celebset':
                models_for_comparison = [m for m in config['models'] if m != 'flux-kontext-max']

            print_common_unintended_changes_across_models(
                matrix_results,
                base_candidates,
                dataset,
                models_for_comparison,
                top_n=10
            )

            # Print unintended change rate summary table
            print_unintended_change_rate_summary_table(
                rate_data_by_subset,
                dataset,
                config['models']
            )

            # Generate bar plots for each subset
            for subset_name, model_rate_data in rate_data_by_subset.items():
                plot_unintended_change_rate_bars(
                    model_rate_data,
                    dataset,
                    config['models'],
                    subset_name,
                    output_dir
                )

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
