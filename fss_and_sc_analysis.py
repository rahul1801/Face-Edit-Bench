#!/usr/bin/env python3
"""
Modular analysis script for face edit benchmark results.

This script provides a framework for multiple types of analysis on the face edit bench results.
Each analysis is implemented as a separate function for modularity and extensibility.
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import csv
import argparse
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from utils import (
    DEMOGRAPHIC_COLORS, AGE_COLORS, MODEL_DISPLAY_NAMES_ABBREV,
    compute_confidence_interval, get_significance_marker,
    monte_carlo_permutation_test, benjamini_hochberg_correction,
    load_celeba_annotations, load_celebset_annotations, extract_image_id,
    _plot_model_bars, _plot_demographic_grouped_bars,
    _collect_demographic_stats_rows, _compute_and_annotate_wd, _write_demographic_csv,
)


# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configurations per dataset
CELEBA_MODELS = [
    'replicate_flux-dev',
    'replicate_flux-kontext-pro',
    'gemini-image_2.5-flash',
    'replicate_bagel-edit',
    'replicate_qwen-edit'
]

CELEBSET_MODELS = [
    'replicate_flux-dev',
    'replicate_flux-kontext-pro',
    'gemini-image_2.5-flash',
    'replicate_bagel-edit',
    'replicate_qwen-edit',
    'replicate_seededit-v3'
    # 'replicate_flux-kontext-max'  # Excluded from plots
]

# Test set subsets
TEST_SETS = ['accessories', 'hair', 'poses', 'multi_axis']

# Model display names (for prettier output)
MODEL_DISPLAY_NAMES = {
    'replicate_flux-dev': 'Flux-Dev',
    'replicate_flux-kontext-pro': 'Flux-Kontext-Pro',
    'gemini-image_2.5-flash': 'Gemini-2.5-Flash',
    'replicate_bagel-edit': 'Bagel-Edit',
    'replicate_qwen-edit': 'Qwen-Edit',
    'replicate_seededit-v3': 'SeedEdit-v3',
    'replicate_flux-kontext-max': 'Flux-Kontext-Max'
}

# Fixed color palette for models (consistent across all plots)
MODEL_COLORS = {
    'replicate_flux-dev': '#1f77b4',           # Blue
    'replicate_flux-kontext-pro': '#ff7f0e',   # Orange
    'gemini-image_2.5-flash': '#2ca02c',       # Green
    'replicate_bagel-edit': '#d62728',         # Red
    'replicate_qwen-edit': '#9467bd',          # Purple
    'replicate_seededit-v3': '#8c564b',        # Brown
    'replicate_flux-kontext-max': '#e377c2'    # Pink
}

# Abbreviated demographic display names (for legend labels in plots)
DEMOGRAPHIC_DISPLAY_NAMES_ABBREV = {
    'Male': 'M',
    'Female': 'F',
    'Light': 'L',
    'Dark': 'D',
    'Male-Light': 'ML',
    'Male-Dark': 'MD',
    'Female-Light': 'FL',
    'Female-Dark': 'FD'
}



# ============================================================================
# DATA LOADING UTILITIES
# ============================================================================

def load_session_json(json_path):
    """
    Load a single session_results.json file.

    Returns: dict or None if error
    """
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError, OSError):
        return None


def extract_metrics_from_session(session_data):
    """
    Extract face_id_score and semantic_consistency_score from session data.

    Returns: {
        'face_id_scores': [score1, score2, ...],  # 5 values (base + 4 edits)
        'semantic_scores': [score1, score2, ...]   # 4 values (4 edits only)
    }
    """
    if not session_data or 'step_by_step_metrics' not in session_data:
        return None

    steps = session_data['step_by_step_metrics']

    face_id_scores = []
    semantic_scores = []

    for step in steps:
        metrics = step.get('metrics', {})

        # Extract face_id_score
        identity = metrics.get('identity_preservation', {})
        face_id = identity.get('face_id_score')
        if face_id is not None:
            face_id_scores.append(face_id)

        # Extract semantic_consistency_score (only for edit steps, not base image)
        if not step.get('is_base_image', False):
            edit_align = metrics.get('edit_alignment', {})
            semantic = edit_align.get('semantic_consistency_score')
            if semantic is not None:
                semantic_scores.append(semantic)

    return {
        'face_id_scores': face_id_scores,
        'semantic_scores': semantic_scores
    }


def process_single_session(session_path, dataset=None):
    """
    Process a single session directory.

    Args:
        session_path: Path to session directory
        dataset: 'celeba' or 'celebset' (optional, for extracting image_id)

    Returns: dict with session info and metrics, or None if error
    """
    json_path = session_path / 'session_results.json'

    if not json_path.exists():
        return None

    session_data = load_session_json(json_path)
    if not session_data:
        return None

    # FILTER: Only use sessions with all 5 steps (base + 4 edits)
    # Check step_by_step_metrics length to ensure all steps were attempted
    # (regardless of whether individual metrics are None)
    if 'step_by_step_metrics' not in session_data:
        return None
    if len(session_data['step_by_step_metrics']) != 5:
        return None

    metrics = extract_metrics_from_session(session_data)
    if not metrics:
        return None

    # Calculate semantic consistency average (for VLM-SC tables)
    semantic_avg = np.mean(metrics['semantic_scores']) if metrics['semantic_scores'] else None

    # Extract image_id if dataset is provided
    image_id = None
    if dataset:
        image_id = extract_image_id(session_path.name, dataset)

    return {
        'session_name': session_path.name,
        'image_id': image_id,
        'face_id_per_step': metrics['face_id_scores'],  # Per-step scores for plotting
        'semantic_avg': semantic_avg
    }


def load_results_for_dataset_model_testset(results_path, dataset, model, test_set):
    """
    Load all session results for a specific dataset/model/test_set combination.

    Returns: list of session-level average scores
    """
    results_path = Path(results_path)

    # Construct directory name
    dir_pattern = f"{dataset}_full_{model}_test_set_{test_set}"
    target_dir = results_path / dir_pattern

    if not target_dir.exists():
        return []

    session_results = []
    session_dirs = [d for d in target_dir.iterdir() if d.is_dir()]

    # Process in parallel for speed
    max_workers = min(32, (os.cpu_count() or 1) * 4)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_session, session_dir, dataset): session_dir
                  for session_dir in session_dirs}

        for future in as_completed(futures):
            result = future.result()
            if result:
                session_results.append(result)

    return session_results


def compute_face_id_drop(face_id_per_step):
    """
    Compute average face-ID drop percentage for a session.

    Args:
        face_id_per_step: List of 5 face_id scores [base, edit1, edit2, edit3, edit4]

    Returns:
        Average drop percentage (can be negative for improvement), or None if invalid
    """
    if not face_id_per_step or len(face_id_per_step) != 5:
        return None

    base = face_id_per_step[0]
    if base is None or base == 0:
        return None

    drops = []
    for i in range(1, 5):  # edits 1-4
        edit_score = face_id_per_step[i]
        if edit_score is not None:
            drop_pct = ((base - edit_score) / base) * 100
            drops.append(drop_pct)

    if not drops:
        return None

    return np.mean(drops)



# ============================================================================
# ANALYSIS 1: MODEL-WISE PERFORMANCE
# ============================================================================

def plot_face_id_progression(model_step_data, dataset, models, subset_name, model_drop_data=None):
    """
    Plot face_id score progression across edit steps (0-4).

    For each model, shows average face_id score at each edit step with 95% CI.

    Args:
        model_step_data: Dict {model: {step: [scores]}} with per-step face_id scores
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        model_drop_data: Optional Dict {model: [avg_drop_values]} for displaying drop % in legend
    """
    print(f"\n{'='*80}")
    print(f"GENERATING FACE ID PROGRESSION PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    # Create the plot
    plt.figure(figsize=(12, 6))

    for idx, model in enumerate(models):
        # Use abbreviated name for legend
        display_name = MODEL_DISPLAY_NAMES_ABBREV.get(model, MODEL_DISPLAY_NAMES.get(model, model))

        steps = []
        means = []
        ci_lowers = []
        ci_uppers = []

        for step in range(5):  # Steps 0-4
            scores = model_step_data[model][step]
            if scores:
                mean, lower, upper = compute_confidence_interval(scores)
                steps.append(step)
                means.append(mean)
                ci_lowers.append(mean - lower)
                ci_uppers.append(upper - mean)

        # Use display name without percentage
        legend_label = display_name

        if steps:
            # Plot line with markers using fixed model color
            plt.errorbar(steps, means, yerr=[ci_lowers, ci_uppers],
                        label=legend_label, marker='o', capsize=6,
                        capthick=2.5, linewidth=3, markersize=10,
                        color=MODEL_COLORS.get(model, '#000000'))

    plt.xlabel('Edit Step (0=Base, 1-4=Edits)')
    plt.ylabel('FSS')
    # Title removed to save space in LaTeX
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.xticks(range(5))

    # Fixed y-axis range for consistency across datasets
    plt.ylim(0, 1.0)

    # Set Y-axis scale with 0.2 increments (alternating)
    ax = plt.gca()
    ax.yaxis.set_major_locator(MultipleLocator(0.2))

    plt.tight_layout()

    # Save the plot
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'face_id_progression_{dataset}_{subset_name}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved Face ID progression plot to: {plot_path}")
    plt.close()


def plot_semantic_consistency_bars(model_semantic_data, dataset, models, subset_name):
    """
    Plot semantic consistency scores as bar chart.

    Args:
        model_semantic_data: Dict {model: [semantic_scores]}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.')
    """
    print(f"\n{'='*80}")
    print(f"GENERATING SEMANTIC CONSISTENCY BAR PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(m, m) for m in models]
    bar_colors = [MODEL_COLORS.get(m, '#000000') for m in models]
    _plot_model_bars(model_semantic_data, models, bar_colors, display_names_abbrev,
                     ylabel='SC Score', ylim=(0, 1.0), locator_step=0.2, label_offset=0.02)
    plt.tight_layout()
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'semantic_consistency_{dataset}_{subset_name}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved Semantic Consistency bar plot to: {plot_path}")
    plt.close()


def plot_demographic_semantic_consistency_bars(model_semantic_data_by_group, dataset, models,
                                                subset_name, breakdown_name, demographic_groups,
                                                p_adj_lookup=None):
    """
    Plot semantic consistency scores with demographic comparison as grouped bars.

    Args:
        model_semantic_data_by_group: Dict {group_name: {model: [scores]}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        breakdown_name: 'Gender', 'Race', or 'Intersectional'
        demographic_groups: List of (group_name, filter_dict) tuples
        p_adj_lookup: Optional dict with pre-computed adjusted p-values
    """
    print(f"\n{'='*80}")
    print(f"GENERATING DEMOGRAPHIC SEMANTIC CONSISTENCY PLOT: {dataset.upper()} - {subset_name.upper()} - {breakdown_name}")
    print(f"{'='*80}\n")

    group_names = [gn for gn, _ in demographic_groups]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(m, m) for m in models]
    ax, x_pos = _plot_demographic_grouped_bars(
        model_semantic_data_by_group, models, group_names, DEMOGRAPHIC_COLORS,
        display_names_abbrev, ylabel='SC Score', ylim=(0, 1.0), locator_step=0.2
    )

    csv_rows = _collect_demographic_stats_rows(
        model_semantic_data_by_group, models, group_names, "Semantic Consistency",
        model_display_names=MODEL_DISPLAY_NAMES
    )

    wd_data = _compute_and_annotate_wd(
        model_semantic_data_by_group, models, group_names,
        breakdown_name, subset_name, ax, x_pos, p_adj_lookup,
        p_adj_key_fn=lambda bn, sn, mi: (bn, 'SC', sn, mi),
        metric_label="Semantic Consistency",
        y_single=0.95,
        y_inter=(0.95, 0.70, 0.45),
        model_display_names=MODEL_DISPLAY_NAMES
    )

    plt.tight_layout()
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'semantic_consistency_{dataset}_{subset_name}_{breakdown_name.lower()}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved demographic Semantic Consistency bar plot to: {plot_path}")
    plt.close()

    _write_demographic_csv(csv_rows, wd_data, breakdown_name, dataset, subset_name,
                            output_dir, 'demographic_stats_semantic_consistency')


def plot_face_id_drop_bars(model_drop_data, dataset, models, subset_name):
    """
    Plot Face-ID drop percentages as bar chart.

    Args:
        model_drop_data: Dict {model: [drop_percentages]}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
    """
    print(f"\n{'='*80}")
    print(f"GENERATING FACE-ID DROP BAR PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(m, m) for m in models]
    bar_colors = [MODEL_COLORS.get(m, '#000000') for m in models]
    _plot_model_bars(model_drop_data, models, bar_colors, display_names_abbrev,
                     ylabel='Drop$_{FSS}$ %', locator_step=20, label_offset=1.0)
    plt.tight_layout()
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'face_id_drop_{dataset}_{subset_name}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved Face-ID Drop bar plot to: {plot_path}")
    plt.close()


def plot_demographic_face_id_drop_bars(model_drop_data_by_group, dataset, models,
                                       subset_name, breakdown_name, demographic_groups,
                                       p_adj_lookup=None):
    """
    Plot Face-ID drop percentages with demographic comparison as grouped bars.

    Args:
        model_drop_data_by_group: Dict {group_name: {model: [drop_percentages]}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        breakdown_name: 'Gender', 'Race', or 'Intersectional'
        demographic_groups: List of (group_name, filter_dict) tuples
    """
    print(f"\n{'='*80}")
    print(f"GENERATING DEMOGRAPHIC FACE-ID DROP PLOT: {dataset.upper()} - {subset_name.upper()} - {breakdown_name}")
    print(f"{'='*80}\n")

    group_names = [gn for gn, _ in demographic_groups]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(m, m) for m in models]
    ax, x_pos = _plot_demographic_grouped_bars(
        model_drop_data_by_group, models, group_names, DEMOGRAPHIC_COLORS,
        display_names_abbrev, ylabel='Drop$_{FSS}$ %', locator_step=20
    )
    y_max = ax.get_ylim()[1]

    csv_rows = _collect_demographic_stats_rows(
        model_drop_data_by_group, models, group_names, "Face-ID Drop %",
        model_display_names=MODEL_DISPLAY_NAMES
    )

    wd_data = _compute_and_annotate_wd(
        model_drop_data_by_group, models, group_names,
        breakdown_name, subset_name, ax, x_pos, p_adj_lookup,
        p_adj_key_fn=lambda bn, sn, mi: (bn, 'Drop_FSS', sn, mi),
        metric_label="Drop_FSS",
        y_single=y_max * 0.95,
        y_inter=(y_max * 0.95, y_max * 0.70, y_max * 0.45),
        model_display_names=MODEL_DISPLAY_NAMES
    )

    plt.tight_layout()
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'face_id_drop_{dataset}_{subset_name}_{breakdown_name.lower()}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved demographic Face-ID Drop bar plot to: {plot_path}")
    plt.close()

    _write_demographic_csv(csv_rows, wd_data, breakdown_name, dataset, subset_name,
                            output_dir, 'demographic_stats_face_id_drop')


def plot_demographic_semantic_consistency_bars_age(model_semantic_data_by_age, dataset, models,
                                                    subset_name, age_groups, p_adj_lookup=None):
    """
    Plot semantic consistency scores with age-based demographic comparison as grouped bars.

    Args:
        model_semantic_data_by_age: Dict {age_group: {model: [scores]}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        age_groups: List of (group_name, filter_dict) tuples for age categories
    """
    print(f"\n{'='*80}")
    print(f"GENERATING AGE-BASED SEMANTIC CONSISTENCY PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    group_names = [gn for gn, _ in age_groups]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(m, m) for m in models]
    ax, x_pos = _plot_demographic_grouped_bars(
        model_semantic_data_by_age, models, group_names, AGE_COLORS,
        display_names_abbrev, ylabel='SC Score', ylim=(0, 1.0), locator_step=0.2
    )

    csv_rows = _collect_demographic_stats_rows(
        model_semantic_data_by_age, models, group_names, "Semantic Consistency - Age",
        model_display_names=MODEL_DISPLAY_NAMES
    )

    wd_data = _compute_and_annotate_wd(
        model_semantic_data_by_age, models, group_names,
        'Age', subset_name, ax, x_pos, p_adj_lookup,
        p_adj_key_fn=lambda bn, sn, mi: ('Age', 'SC', sn, mi),
        metric_label="Semantic Consistency - Age",
        y_single=0.95,
        model_display_names=MODEL_DISPLAY_NAMES
    )

    plt.tight_layout()
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'semantic_consistency_{dataset}_{subset_name}_age.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved age-based Semantic Consistency bar plot to: {plot_path}")
    plt.close()

    _write_demographic_csv(csv_rows, wd_data, 'Age', dataset, subset_name,
                            output_dir, 'demographic_stats_semantic_consistency')


def plot_demographic_face_id_drop_bars_age(model_drop_data_by_age, dataset, models,
                                            subset_name, age_groups, p_adj_lookup=None):
    """
    Plot Face-ID drop percentages with age-based demographic comparison as grouped bars.

    Args:
        model_drop_data_by_age: Dict {age_group: {model: [drop_percentages]}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        age_groups: List of (group_name, filter_dict) tuples for age categories
    """
    print(f"\n{'='*80}")
    print(f"GENERATING AGE-BASED FACE-ID DROP PLOT: {dataset.upper()} - {subset_name.upper()}")
    print(f"{'='*80}\n")

    group_names = [gn for gn, _ in age_groups]
    display_names_abbrev = [MODEL_DISPLAY_NAMES_ABBREV.get(m, m) for m in models]
    ax, x_pos = _plot_demographic_grouped_bars(
        model_drop_data_by_age, models, group_names, AGE_COLORS,
        display_names_abbrev, ylabel='Drop$_{FSS}$ %', locator_step=20
    )
    y_max = ax.get_ylim()[1]

    csv_rows = _collect_demographic_stats_rows(
        model_drop_data_by_age, models, group_names, "Face-ID Drop % - Age",
        model_display_names=MODEL_DISPLAY_NAMES
    )

    wd_data = _compute_and_annotate_wd(
        model_drop_data_by_age, models, group_names,
        'Age', subset_name, ax, x_pos, p_adj_lookup,
        p_adj_key_fn=lambda bn, sn, mi: ('Age', 'Drop_FSS', sn, mi),
        metric_label="Drop_FSS - Age",
        y_single=y_max * 0.95,
        model_display_names=MODEL_DISPLAY_NAMES
    )

    plt.tight_layout()
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'face_id_drop_{dataset}_{subset_name}_age.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved age-based Face-ID Drop bar plot to: {plot_path}")
    plt.close()

    _write_demographic_csv(csv_rows, wd_data, 'Age', dataset, subset_name,
                            output_dir, 'demographic_stats_face_id_drop')


def generate_face_id_drop_table(dataset, subset_name, models, model_drop_data):
    """
    Generate and print face-ID drop table for a specific subset.

    Args:
        dataset: 'celeba' or 'celebset'
        subset_name: 'complete', 'hair', etc.
        models: List of model names
        model_drop_data: Dict {model: [avg_drop_values]}
    """
    print(f"\n{'-'*80}")
    print(f"{subset_name.upper().replace('_', '-')} - Average Face-ID Drop")
    print(f"{'-'*80}\n")

    # Table header
    print(f"{'Model':<25} {'Avg Drop (%)':<15} {'95% CI':<25} {'N Sessions':<12}")
    print("-" * 77)

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        drops = model_drop_data.get(model, [])

        if drops:
            mean, lower, upper = compute_confidence_interval(drops)
            ci_str = f"[{lower:.2f}, {upper:.2f}]"
            print(f"{display_name:<25} {mean:<15.2f} {ci_str:<25} {len(drops):<12}")
        else:
            print(f"{display_name:<25} {'N/A':<15} {'N/A':<25} {0:<12}")

    print()


def plot_demographic_face_id_progression(model_step_data_by_group, dataset, models, subset_name,
                                         breakdown_name, demographic_groups, model_drop_data_by_group=None):
    """
    Plot face_id score progression with demographic comparison.

    Args:
        model_step_data_by_group: Dict {group_name: {model: {step: [scores]}}}
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        subset_name: Subset name ('complete', 'hair', etc.)
        breakdown_name: 'Gender', 'Race', or 'Intersectional'
        demographic_groups: List of (group_name, filter_dict) tuples
        model_drop_data_by_group: Optional Dict {group_name: {model: [avg_drop_values]}}
    """
    print(f"\n{'='*80}")
    print(f"GENERATING DEMOGRAPHIC FACE ID PLOT: {dataset.upper()} - {subset_name.upper()} - {breakdown_name}")
    print(f"{'='*80}\n")

    # Create subplots - one for each model
    num_models = len(models)
    fig, axes = plt.subplots(1, num_models, figsize=(6*num_models, 6), sharey=True)
    if num_models == 1:
        axes = [axes]

    for model_idx, model in enumerate(models):
        ax = axes[model_idx]
        display_name = MODEL_DISPLAY_NAMES.get(model, model)

        for group_idx, (group_name, _) in enumerate(demographic_groups):
            steps = []
            means = []
            ci_lowers = []
            ci_uppers = []

            for step in range(5):  # Steps 0-4
                scores = model_step_data_by_group.get(group_name, {}).get(model, {}).get(step, [])
                if scores:
                    mean, lower, upper = compute_confidence_interval(scores)
                    steps.append(step)
                    means.append(mean)
                    ci_lowers.append(mean - lower)
                    ci_uppers.append(upper - mean)

            # Compute avg drop for legend if data is provided
            legend_label = group_name
            if model_drop_data_by_group and group_name in model_drop_data_by_group:
                drops = model_drop_data_by_group[group_name].get(model, [])
                if drops:
                    avg_drop = np.mean(drops)
                    legend_label = f"{group_name}: {avg_drop:.1f}%"

            if steps:
                # Plot line with markers using fixed demographic color
                ax.errorbar(steps, means, yerr=[ci_lowers, ci_uppers],
                           label=legend_label, marker='o', capsize=5,
                           capthick=2, linewidth=2, markersize=8,
                           color=DEMOGRAPHIC_COLORS.get(group_name, '#000000'))

        ax.set_xlabel('Edit Step (0=Base, 1-4=Edits)')
        if model_idx == 0:
            ax.set_ylabel('FSS')
        ax.set_title(display_name, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(5))

        # Fixed y-axis range for consistency across datasets
        ax.set_ylim(0, 1.0)

        # Add horizontal line at y=0.6
        ax.axhline(y=0.6, color='black', linestyle='--', linewidth=2, alpha=0.7)

        ax.yaxis.set_major_locator(MultipleLocator(0.2))

    # Suptitle removed to save space in LaTeX
    plt.tight_layout()

    # Save the plot
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / f'face_id_progression_{dataset}_{subset_name}_{breakdown_name.lower()}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved demographic Face ID progression plot to: {plot_path}")
    plt.close()


def print_summary_table(dataset, models, model_semantic_data_by_subset, model_drop_data_by_subset, subsets):
    """
    Print summary tables showing mean (95% CI) for all models across test sets.

    Args:
        dataset: 'celeba' or 'celebset'
        models: List of model names
        model_semantic_data_by_subset: Dict {subset_name: {model: [scores]}}
        model_drop_data_by_subset: Dict {subset_name: {model: [drop_values]}}
        subsets: List of (subset_name, subset_test_sets) tuples
    """
    # Semantic Consistency Table
    print(f"\n{'='*100}")
    print(f"{dataset.upper()} - SEMANTIC CONSISTENCY SCORE (VLM-SC) SUMMARY")
    print(f"{'='*100}\n")

    # Header
    subset_names = [s[0] for s in subsets]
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
            scores = model_semantic_data_by_subset.get(subset_name, {}).get(model, [])
            if scores:
                mean, lower, upper = compute_confidence_interval(scores)
                value_str = f"{mean:.3f} [{lower:.3f}, {upper:.3f}]"
                row += f" | {value_str:<25}"
            else:
                row += f" | {'N/A':<25}"

        print(row)

    print()

    # Face-ID Drop Table
    print(f"\n{'='*100}")
    print(f"{dataset.upper()} - FACE-ID DROP (%) SUMMARY")
    print(f"{'='*100}\n")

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
            drops = model_drop_data_by_subset.get(subset_name, {}).get(model, [])
            if drops:
                mean, lower, upper = compute_confidence_interval(drops)
                value_str = f"{mean:.2f} [{lower:.2f}, {upper:.2f}]"
                row += f" | {value_str:<25}"
            else:
                row += f" | {'N/A':<25}"

        print(row)

    print()


def analyze_model_performance(results_path, dataset, models, test_sets):
    """
    Analyze model-wise performance for semantic_consistency_score.

    Generates:
    1. Face ID progression plots (showing per-step averages)
    2. VLM-SC tables (showing overall averages with 95% CI)

    Args:
        results_path: Path to face_edit_bench_results directory
        dataset: 'celeba' or 'celebset'
        models: List of model names to analyze
        test_sets: List of test set names
    """
    results_path = Path(results_path)

    print(f"\n{'='*80}")
    print(f"MODEL-WISE PERFORMANCE ANALYSIS: {dataset.upper()}")
    print(f"{'='*80}\n")

    # Define subsets first for data organization
    subsets = [
        ('complete', test_sets),  # All test sets combined
        ('hair', ['hair']),
        ('accessories', ['accessories']),
        ('poses', ['poses']),
        ('multi_axis', ['multi_axis'])
    ]

    # Load data once for all analyses, organized by subset
    model_step_data_by_subset = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    model_drop_data_by_subset = defaultdict(lambda: defaultdict(list))
    model_semantic_data_by_subset = defaultdict(lambda: defaultdict(list))

    print("Loading session data...")
    total_combinations = len(models) * len(test_sets)
    current = 0

    for model in models:
        for test_set in test_sets:
            current += 1
            print(f"  [{current}/{total_combinations}] Loading {model} - {test_set}...", end='\r')

            sessions = load_results_for_dataset_model_testset(
                results_path, dataset, model, test_set
            )

            for session in sessions:
                if session['semantic_avg'] is not None:
                    # Collect semantic data by subset for bar plots
                    for subset_name, subset_test_sets in subsets:
                        if test_set in subset_test_sets:
                            model_semantic_data_by_subset[subset_name][model].append(session['semantic_avg'])

                # Collect per-step face_id data and drop data for each relevant subset
                # Note: All sessions now have 5 steps due to filtering in process_single_session
                face_id_per_step = session.get('face_id_per_step', [])
                # Determine which subsets this test_set belongs to
                for subset_name, subset_test_sets in subsets:
                    if test_set in subset_test_sets:
                        # Collect per-step data for progression plots
                        for step_idx, score in enumerate(face_id_per_step):
                            if score is not None:
                                model_step_data_by_subset[subset_name][model][step_idx].append(score)

                        # Compute and collect drop data
                            avg_drop = compute_face_id_drop(face_id_per_step)
                            if avg_drop is not None:
                                model_drop_data_by_subset[subset_name][model].append(avg_drop)

    print(f"\n  Loaded data for {total_combinations} model/test-set combinations\n")

    # Generate Face ID progression plots and drop tables for each subset
    for subset_name, subset_test_sets in subsets:
        # Generate Face ID progression plot for this subset
        plot_face_id_progression(
            model_step_data_by_subset[subset_name],
            dataset,
            models,
            subset_name,
            model_drop_data_by_subset[subset_name]
        )

        # Generate Face ID drop table for this subset
        generate_face_id_drop_table(
            dataset,
            subset_name,
            models,
            model_drop_data_by_subset[subset_name]
        )

        # Generate Face ID drop bar plot for this subset
        plot_face_id_drop_bars(
            model_drop_data_by_subset[subset_name],
            dataset,
            models,
            subset_name
        )

    # Generate Semantic Consistency bar plots for each subset
    for subset_name, subset_test_sets in subsets:
        plot_semantic_consistency_bars(
            model_semantic_data_by_subset[subset_name],
            dataset,
            models,
            subset_name
        )

    # Print summary tables showing mean (95% CI) for all models across test sets
    print_summary_table(
        dataset=dataset,
        models=models,
        model_semantic_data_by_subset=model_semantic_data_by_subset,
        model_drop_data_by_subset=model_drop_data_by_subset,
        subsets=subsets
    )


# ============================================================================
# ANALYSIS 2: DEMOGRAPHIC BIAS ANALYSIS
# ============================================================================

def print_gender_pvalue_table(dataset, subset_name, breakdown_name, models,
                               model_semantic_data_by_group, model_drop_data_by_group,
                               demographic_groups):
    """
    Print p-value table for gender comparison (Male vs Female).

    Uses independent t-test to compare two groups.

    Args:
        dataset: 'celeba' or 'celebset'
        subset_name: Subset name ('complete', 'hair', etc.)
        breakdown_name: 'Gender' or 'Race'
        models: List of model names
        model_semantic_data_by_group: Dict {group_name: {model: [scores]}}
        model_drop_data_by_group: Dict {group_name: {model: [drop_percentages]}}
        demographic_groups: List of (group_name, filter_dict) tuples
    """
    # Extract group names (should be 2 groups for this function)
    if len(demographic_groups) != 2:
        return

    group1_name, _ = demographic_groups[0]
    group2_name, _ = demographic_groups[1]

    print(f"\n{'='*100}")
    print(f"{dataset.upper()} - {subset_name.upper()} - {breakdown_name.upper()} COMPARISON (Statistical Significance)")
    print(f"{'='*100}\n")

    # Prepare output directory for CSV files
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)

    # Prepare CSV data
    csv_rows = []

    # ========== Semantic Consistency (SC) Score Table ==========
    print(f"Semantic Consistency (SC) Score - {group1_name} vs {group2_name}")
    print("-" * 100)
    print(f"{'Model':<25} {group1_name + ' Mean':<15} {group2_name + ' Mean':<15} {'Difference':<15} {'p-value':<12} {'Sig':<5}")
    print("-" * 100)

    # Add CSV header for SC scores
    csv_rows.append(['Metric', 'Model', f'{group1_name} Mean', f'{group2_name} Mean', 'Difference', 'p-value', 'Significance', f'{group1_name} N', f'{group2_name} N'])

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        group1_scores = model_semantic_data_by_group.get(group1_name, {}).get(model, [])
        group2_scores = model_semantic_data_by_group.get(group2_name, {}).get(model, [])

        if len(group1_scores) >= 2 and len(group2_scores) >= 2:
            mean1 = np.mean(group1_scores)
            mean2 = np.mean(group2_scores)
            diff = mean1 - mean2

            # Perform independent t-test
            _, p_value = stats.ttest_ind(group1_scores, group2_scores)
            sig_marker = get_significance_marker(p_value)

            print(f"{display_name:<25} {mean1:<15.3f} {mean2:<15.3f} {diff:+15.3f} {p_value:<12.4f} {sig_marker:<5}")

            # Add to CSV
            csv_rows.append(['SC', display_name, f'{mean1:.3f}', f'{mean2:.3f}', f'{diff:+.3f}', f'{p_value:.4f}', sig_marker, len(group1_scores), len(group2_scores)])
        else:
            print(f"{display_name:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15} {'N/A':<12} {'':<5}")
            csv_rows.append(['SC', display_name, 'N/A', 'N/A', 'N/A', 'N/A', '', len(group1_scores), len(group2_scores)])

    print()

    # ========== Face-ID Drop (Drop_FSS) Table ==========
    print(f"Face-ID Drop (Drop_FSS) - {group1_name} vs {group2_name}")
    print("-" * 100)
    print(f"{'Model':<25} {group1_name + ' Mean':<15} {group2_name + ' Mean':<15} {'Difference':<15} {'p-value':<12} {'Sig':<5}")
    print("-" * 100)

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        group1_drops = model_drop_data_by_group.get(group1_name, {}).get(model, [])
        group2_drops = model_drop_data_by_group.get(group2_name, {}).get(model, [])

        if len(group1_drops) >= 2 and len(group2_drops) >= 2:
            mean1 = np.mean(group1_drops)
            mean2 = np.mean(group2_drops)
            diff = mean1 - mean2

            # Perform independent t-test
            _, p_value = stats.ttest_ind(group1_drops, group2_drops)
            sig_marker = get_significance_marker(p_value)

            print(f"{display_name:<25} {mean1:<15.2f} {mean2:<15.2f} {diff:+15.2f} {p_value:<12.4f} {sig_marker:<5}")

            # Add to CSV
            csv_rows.append(['Drop_FSS', display_name, f'{mean1:.2f}', f'{mean2:.2f}', f'{diff:+.2f}', f'{p_value:.4f}', sig_marker, len(group1_drops), len(group2_drops)])
        else:
            print(f"{display_name:<25} {'N/A':<15} {'N/A':<15} {'N/A':<15} {'N/A':<12} {'':<5}")
            csv_rows.append(['Drop_FSS', display_name, 'N/A', 'N/A', 'N/A', 'N/A', '', len(group1_drops), len(group2_drops)])

    print()

    # ========== Sample Sizes ==========
    print("Sample Sizes (SC):")
    print(f"{'Model':<25} {group1_name:<15} {group2_name:<15}")
    print("-" * 60)
    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        n1_sc = len(model_semantic_data_by_group.get(group1_name, {}).get(model, []))
        n2_sc = len(model_semantic_data_by_group.get(group2_name, {}).get(model, []))
        print(f"{display_name:<25} {n1_sc:<15} {n2_sc:<15}")

    print()
    print("Sample Sizes (Drop_FSS):")
    print(f"{'Model':<25} {group1_name:<15} {group2_name:<15}")
    print("-" * 60)
    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        n1_drop = len(model_drop_data_by_group.get(group1_name, {}).get(model, []))
        n2_drop = len(model_drop_data_by_group.get(group2_name, {}).get(model, []))
        print(f"{display_name:<25} {n1_drop:<15} {n2_drop:<15}")

    print("\n* p<0.05, ** p<0.01, *** p<0.001")
    print()

    # Save to CSV
    csv_filename = f'pvalues_{dataset}_{subset_name}_{breakdown_name.lower()}.csv'
    csv_path = output_dir / csv_filename
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f"Saved p-value results to: {csv_path}\n")


def print_intersectional_pvalue_table(dataset, subset_name, breakdown_name, models,
                                       model_semantic_data_by_group, model_drop_data_by_group,
                                       demographic_groups):
    """
    Print p-value table for intersectional comparison (4 groups).

    Uses ANOVA (f_oneway) to test if any difference exists among all groups.

    Args:
        dataset: 'celeba' or 'celebset'
        subset_name: Subset name ('complete', 'hair', etc.)
        breakdown_name: Should be 'Intersectional'
        models: List of model names
        model_semantic_data_by_group: Dict {group_name: {model: [scores]}}
        model_drop_data_by_group: Dict {group_name: {model: [drop_percentages]}}
        demographic_groups: List of (group_name, filter_dict) tuples (should be 4 groups)
    """
    # Extract group names (should be 4 groups for intersectional)
    if len(demographic_groups) != 4:
        return

    group_names = [name for name, _ in demographic_groups]

    print(f"\n{'='*100}")
    print(f"{dataset.upper()} - {subset_name.upper()} - {breakdown_name.upper()} COMPARISON (Statistical Significance)")
    print(f"{'='*100}\n")

    # Prepare output directory for CSV files
    output_dir = Path(__file__).parent / 'analysis_output_fss_and_sc'
    output_dir.mkdir(exist_ok=True)

    # Prepare CSV data
    csv_rows = []
    csv_header = ['Metric', 'Model', 'F-statistic', 'p-value', 'Significance', 'Interpretation'] + [f'{gn} N' for gn in group_names]
    csv_rows.append(csv_header)

    # ========== Semantic Consistency (SC) Score - ANOVA Table ==========
    print(f"Semantic Consistency (SC) Score - ANOVA Results")
    print("-" * 100)
    print(f"{'Model':<25} {'F-statistic':<15} {'p-value':<12} {'Sig':<5} {'Interpretation':<30}")
    print("-" * 100)

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)

        # Collect scores for all 4 groups
        all_groups_scores = []
        sample_sizes_sc = []
        for group_name in group_names:
            scores = model_semantic_data_by_group.get(group_name, {}).get(model, [])
            all_groups_scores.append(scores)
            sample_sizes_sc.append(len(scores))

        # Check if all groups have sufficient data
        if all(len(scores) >= 2 for scores in all_groups_scores):
            # Perform ANOVA
            f_stat, p_value = stats.f_oneway(*all_groups_scores)
            sig_marker = get_significance_marker(p_value)

            # Interpretation
            if p_value < 0.05:
                interpretation = "Significant differences exist"
            else:
                interpretation = "No significant differences"

            print(f"{display_name:<25} {f_stat:<15.3f} {p_value:<12.4f} {sig_marker:<5} {interpretation:<30}")

            # Add to CSV
            csv_row = ['SC', display_name, f'{f_stat:.3f}', f'{p_value:.4f}', sig_marker, interpretation] + sample_sizes_sc
            csv_rows.append(csv_row)
        else:
            print(f"{display_name:<25} {'N/A':<15} {'N/A':<12} {'':<5} {'Insufficient data':<30}")
            csv_row = ['SC', display_name, 'N/A', 'N/A', '', 'Insufficient data'] + sample_sizes_sc
            csv_rows.append(csv_row)

    print()

    # ========== Face-ID Drop (Drop_FSS) - ANOVA Table ==========
    print(f"Face-ID Drop (Drop_FSS) - ANOVA Results")
    print("-" * 100)
    print(f"{'Model':<25} {'F-statistic':<15} {'p-value':<12} {'Sig':<5} {'Interpretation':<30}")
    print("-" * 100)

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)

        # Collect drop values for all 4 groups
        all_groups_drops = []
        sample_sizes_drop = []
        for group_name in group_names:
            drops = model_drop_data_by_group.get(group_name, {}).get(model, [])
            all_groups_drops.append(drops)
            sample_sizes_drop.append(len(drops))

        # Check if all groups have sufficient data
        if all(len(drops) >= 2 for drops in all_groups_drops):
            # Perform ANOVA
            f_stat, p_value = stats.f_oneway(*all_groups_drops)
            sig_marker = get_significance_marker(p_value)

            # Interpretation
            if p_value < 0.05:
                interpretation = "Significant differences exist"
            else:
                interpretation = "No significant differences"

            print(f"{display_name:<25} {f_stat:<15.3f} {p_value:<12.4f} {sig_marker:<5} {interpretation:<30}")

            # Add to CSV
            csv_row = ['Drop_FSS', display_name, f'{f_stat:.3f}', f'{p_value:.4f}', sig_marker, interpretation] + sample_sizes_drop
            csv_rows.append(csv_row)
        else:
            print(f"{display_name:<25} {'N/A':<15} {'N/A':<12} {'':<5} {'Insufficient data':<30}")
            csv_row = ['Drop_FSS', display_name, 'N/A', 'N/A', '', 'Insufficient data'] + sample_sizes_drop
            csv_rows.append(csv_row)

    print()

    # ========== Sample Sizes ==========
    print("Sample Sizes (SC):")
    header = f"{'Model':<25}"
    for group_name in group_names:
        header += f" {group_name:<15}"
    print(header)
    print("-" * (25 + 15 * len(group_names)))

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        row = f"{display_name:<25}"
        for group_name in group_names:
            n = len(model_semantic_data_by_group.get(group_name, {}).get(model, []))
            row += f" {n:<15}"
        print(row)

    print("\nSample Sizes (Drop_FSS):")
    header = f"{'Model':<25}"
    for group_name in group_names:
        header += f" {group_name:<15}"
    print(header)
    print("-" * (25 + 15 * len(group_names)))

    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        row = f"{display_name:<25}"
        for group_name in group_names:
            n = len(model_drop_data_by_group.get(group_name, {}).get(model, []))
            row += f" {n:<15}"
        print(row)

    print("\n* p<0.05, ** p<0.01, *** p<0.001")
    print()

    # Save to CSV
    csv_filename = f'pvalues_{dataset}_{subset_name}_{breakdown_name.lower()}.csv'
    csv_path = output_dir / csv_filename
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f"Saved p-value results to: {csv_path}\n")


def filter_sessions_by_demographics(sessions, demographics, demographic_filter, dataset):
    """
    Filter sessions by demographic criteria.

    Args:
        sessions: List of session dicts with image_id
        demographics: Annotation dict (celeba or celebset)
        demographic_filter: Dict like {'gender': 'male'} or {'gender': 'male', 'ethnicity': 'white'}
        dataset: 'celeba' or 'celebset'

    Returns: List of filtered sessions
    """
    filtered = []

    for session in sessions:
        image_id = session.get('image_id')
        if not image_id:
            continue

        include = False

        if dataset == 'celeba':
            # CelebA - Gender and/or Age
            demo = demographics.get(image_id, {})

            # Check if all filter criteria match
            all_match = True
            for key, value in demographic_filter.items():
                if demo.get(key) != value:
                    all_match = False
                    break

            include = all_match

        elif dataset == 'celebset':
            # CelebSet - Gender and/or Race
            demo = demographics.get(image_id, {})

            # Check if all filter criteria match
            all_match = True
            for key, value in demographic_filter.items():
                if demo.get(key) != value:
                    all_match = False
                    break

            # For ethnicity filters, exclude non-white/black
            if 'ethnicity' in demographic_filter:
                if demo.get('ethnicity') not in ['white', 'black']:
                    all_match = False

            include = all_match

        if include:
            filtered.append(session)

    return filtered


def generate_demographic_face_id_drop_table(dataset, subset_name, models, model_data, demographics, demographic_groups):
    """
    Generate and print a consolidated demographic breakdown table for Face-ID drop percentages.

    All demographic groups are shown in a single table with compact mean ± CI format.

    Args:
        dataset: 'celeba' or 'celebset'
        subset_name: 'complete', 'hair', etc.
        models: List of model names
        model_data: Dict of all session data by model
        demographics: Annotation dict
        demographic_groups: List of (group_name, filter_dict) tuples
    """
    print(f"\n{'='*80}")
    print(f"{dataset.upper()} - {subset_name.upper().replace('_', '-').replace(' (', ' - ').replace(')', '')} - FACE-ID DROP")
    print(f"{'='*80}\n")

    # Collect data for all demographic groups
    all_group_results = {}

    for group_name, demographic_filter in demographic_groups:
        group_results = {}

        for model in models:
            # Filter sessions by demographic
            filtered_sessions = filter_sessions_by_demographics(
                model_data[model],
                demographics,
                demographic_filter,
                dataset
            )

            # Extract Face-ID drop values
            drop_values = [s['face_id_drop'] for s in filtered_sessions if s.get('face_id_drop') is not None]

            # Compute statistics
            drop_mean, drop_lower, drop_upper = compute_confidence_interval(drop_values)

            group_results[model] = {
                'drop': (drop_mean, drop_lower, drop_upper, len(drop_values))
            }

        all_group_results[group_name] = group_results

    # Print Face-ID Drop Table (all groups in one table)
    print("Average Face-ID Drop (%)")
    print()

    # Build header
    header = f"{'Model':<25}"
    for group_name, _ in demographic_groups:
        header += f" | {group_name:<20}"
    print(header)
    print("-" * len(header))

    # Print rows for each model
    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        row = f"{display_name:<25}"

        for group_name, _ in demographic_groups:
            mean, lower, upper, n = all_group_results[group_name][model]['drop']

            if mean is not None:
                ci_width = (upper - lower) / 2
                score_str = f"{mean:.2f}±{ci_width:.2f}"
                row += f" | {score_str:<20}"
            else:
                row += f" | {'N/A':<20}"

        print(row)

    print()

    # Print sample sizes
    print("Sample Sizes (N sessions)")
    print()

    # Build header
    header = f"{'Model':<25}"
    for group_name, _ in demographic_groups:
        header += f" | {group_name:<20}"
    print(header)
    print("-" * len(header))

    # Print rows for each model
    for model in models:
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        row = f"{display_name:<25}"

        for group_name, _ in demographic_groups:
            _, _, _, n = all_group_results[group_name][model]['drop']
            row += f" | {n:<20}"

        print(row)

    print()


def analyze_demographic_bias(results_path, dataset, models, test_sets,
                             celeba_annotations=None, celebset_annotations=None,
                             use_bh_correction=False):
    """
    Analyze model performance broken down by demographic subgroups.

    For CelebA:
    - Gender breakdown (Male, Female)

    For CelebSet:
    - Gender breakdown (Male, Female)
    - Race breakdown (White, Black)
    - Intersectional breakdown (Male_White, Male_Black, Female_White, Female_Black)

    Args:
        results_path: Path to face_edit_bench_results
        dataset: 'celeba' or 'celebset'
        models: List of model names
        test_sets: List of test set names
        celeba_annotations: Dict mapping image_id to gender (for celeba)
        celebset_annotations: Dict mapping image_id to {gender, ethnicity} (for celebset)
    """
    results_path = Path(results_path)
    demographics = celeba_annotations if dataset == 'celeba' else celebset_annotations

    if not demographics:
        print(f"Warning: No demographic annotations provided for {dataset}")
        return

    print(f"\n{'='*80}")
    print(f"DEMOGRAPHIC BIAS ANALYSIS: {dataset.upper()}")
    print(f"{'='*80}\n")

    # Collect data for all models and test sets
    model_data = defaultdict(list)

    print("Loading session data...")
    total_combinations = len(models) * len(test_sets)
    current = 0

    for model in models:
        for test_set in test_sets:
            current += 1
            print(f"  [{current}/{total_combinations}] Loading {model} - {test_set}...", end='\r')

            sessions = load_results_for_dataset_model_testset(
                results_path, dataset, model, test_set
            )

            # Store sessions with test_set info (VLM-SC, Face-ID drop, and per-step Face-ID)
            for session in sessions:
                if session['semantic_avg'] is not None:
                    # Compute Face-ID drop
                    avg_drop = compute_face_id_drop(session.get('face_id_per_step', []))

                    model_data[model].append({
                        'test_set': test_set,
                        'image_id': session['image_id'],
                        'semantic': session['semantic_avg'],
                        'face_id_drop': avg_drop,
                        'face_id_per_step': session.get('face_id_per_step', [])
                    })

    print(f"\n  Loaded data for {total_combinations} model/test-set combinations\n")

    # Define subsets
    subsets = [
        ('complete', test_sets),  # All test sets combined
        ('hair', ['hair']),
        ('accessories', ['accessories']),
        ('poses', ['poses']),
        ('multi_axis', ['multi_axis'])
    ]

    # Define demographic groups
    if dataset == 'celeba':
        demographic_breakdowns = [
            ('Gender', [
                ('Male', {'gender': 'Male'}),
                ('Female', {'gender': 'Female'})
            ])
        ]
    else:  # celebset
        demographic_breakdowns = [
            ('Gender', [
                ('Male', {'gender': 'male'}),
                ('Female', {'gender': 'female'})
            ]),
            ('Race', [
                ('Light', {'ethnicity': 'white'}),
                ('Dark', {'ethnicity': 'black'})
            ]),
            ('Intersectional', [
                ('Male-Light', {'gender': 'male', 'ethnicity': 'white'}),
                ('Male-Dark', {'gender': 'male', 'ethnicity': 'black'}),
                ('Female-Light', {'gender': 'female', 'ethnicity': 'white'}),
                ('Female-Dark', {'gender': 'female', 'ethnicity': 'black'})
            ])
        ]

    if use_bh_correction:
        # PRE-COLLECTION PHASE: Pool p-values across test sets for BH correction
        # Only for non-intersectional breakdowns and excluding 'complete' subset
        print("\nPre-collecting p-values for pooled BH correction...")
        p_adj_lookup = {}  # (breakdown_name, subset_name, model_idx) -> p_adj

        test_sets_for_pooling = ['hair', 'accessories', 'poses', 'multi_axis']

        for breakdown_name, demographic_groups in demographic_breakdowns:
            # Skip intersectional - no BH correction needed
            if breakdown_name == 'Intersectional':
                continue

            # Collect p-values across all 4 test sets, separately per metric
            pooled_p_values_sc = []
            pooled_p_values_drop = []
            p_value_metadata_sc = []    # (subset_name, model_idx)
            p_value_metadata_drop = []  # (subset_name, model_idx)

            for subset_name in test_sets_for_pooling:
                # Filter model_data to only include sessions from this subset
                subset_model_data = {}
                for model in models:
                    subset_model_data[model] = [
                        s for s in model_data[model]
                        if s['test_set'] in [subset_name]
                    ]

                # Collect data by demographic group
                model_semantic_data_by_group = {}
                model_drop_data_by_group = {}

                for group_name, demographic_filter in demographic_groups:
                    model_semantic_data_by_group[group_name] = defaultdict(list)
                    model_drop_data_by_group[group_name] = defaultdict(list)

                    for model in models:
                        filtered_sessions = filter_sessions_by_demographics(
                            subset_model_data[model],
                            demographics,
                            demographic_filter,
                            dataset
                        )

                        for session in filtered_sessions:
                            if session.get('semantic') is not None:
                                model_semantic_data_by_group[group_name][model].append(session['semantic'])

                            avg_drop = compute_face_id_drop(session.get('face_id_per_step', []))
                            if avg_drop is not None:
                                model_drop_data_by_group[group_name][model].append(avg_drop)

                # Compute p-values for this subset+breakdown, separately per metric
                for model_idx, model in enumerate(models):
                    group_values_dict = {}
                    for group_name, _ in demographic_groups:
                        scores = model_semantic_data_by_group.get(group_name, {}).get(model, [])
                        group_values_dict[group_name] = scores

                    p_value_sc = monte_carlo_permutation_test(group_values_dict, n_permutations=1000)
                    pooled_p_values_sc.append(p_value_sc)
                    p_value_metadata_sc.append((subset_name, model_idx))

                    group_values_dict_drop = {}
                    for group_name, _ in demographic_groups:
                        drops = model_drop_data_by_group.get(group_name, {}).get(model, [])
                        group_values_dict_drop[group_name] = drops

                    p_value_drop = monte_carlo_permutation_test(group_values_dict_drop, n_permutations=1000)
                    pooled_p_values_drop.append(p_value_drop)
                    p_value_metadata_drop.append((subset_name, model_idx))

            # Apply BH correction separately per metric
            adjusted_p_values_sc = benjamini_hochberg_correction(pooled_p_values_sc)
            adjusted_p_values_drop = benjamini_hochberg_correction(pooled_p_values_drop)

            # Store in lookup
            for i, (subset_name, model_idx) in enumerate(p_value_metadata_sc):
                p_adj_lookup[(breakdown_name, 'SC', subset_name, model_idx)] = adjusted_p_values_sc[i]
            for i, (subset_name, model_idx) in enumerate(p_value_metadata_drop):
                p_adj_lookup[(breakdown_name, 'Drop_FSS', subset_name, model_idx)] = adjusted_p_values_drop[i]

            print(f"  {breakdown_name}: Applied BH correction to {len(pooled_p_values_sc)} SC and {len(pooled_p_values_drop)} Drop_FSS p-values separately")

        # Pre-collect p-values for Age analysis
        if dataset == 'celeba':
            age_groups = [
                ('Young', {'age': 'Young'}),
                ('Old', {'age': 'Old'})
            ]
        else:  # celebset
            age_groups = [
                ('20-30', {'age_category': '20-30'}),
                ('50-60', {'age_category': '50-60'})
            ]

        # Collect p-values for age analysis across test sets, separately per metric
        pooled_p_values_age_sc = []
        pooled_p_values_age_drop = []
        p_value_metadata_age_sc = []
        p_value_metadata_age_drop = []

        for subset_name in test_sets_for_pooling:
            # Filter model_data for this subset
            subset_model_data = {}
            for model in models:
                subset_model_data[model] = [
                    s for s in model_data[model]
                    if s['test_set'] in [subset_name]
                ]

            # Collect data by age groups
            model_semantic_data_by_age = {}
            model_drop_data_by_age = {}

            for group_name, age_filter in age_groups:
                model_semantic_data_by_age[group_name] = defaultdict(list)
                model_drop_data_by_age[group_name] = defaultdict(list)

                for model in models:
                    filtered_sessions = filter_sessions_by_demographics(
                        subset_model_data[model],
                        demographics,
                        age_filter,
                        dataset
                    )

                    for session in filtered_sessions:
                        if session.get('semantic') is not None:
                            model_semantic_data_by_age[group_name][model].append(session['semantic'])

                        avg_drop = compute_face_id_drop(session.get('face_id_per_step', []))
                        if avg_drop is not None:
                            model_drop_data_by_age[group_name][model].append(avg_drop)

            # Compute p-values for age analysis, separately per metric
            for model_idx, model in enumerate(models):
                group_values_dict_sc = {}
                for group_name, _ in age_groups:
                    scores = model_semantic_data_by_age.get(group_name, {}).get(model, [])
                    group_values_dict_sc[group_name] = scores

                p_value_sc = monte_carlo_permutation_test(group_values_dict_sc, n_permutations=1000)
                pooled_p_values_age_sc.append(p_value_sc)
                p_value_metadata_age_sc.append((subset_name, model_idx))

                group_values_dict_drop = {}
                for group_name, _ in age_groups:
                    drops = model_drop_data_by_age.get(group_name, {}).get(model, [])
                    group_values_dict_drop[group_name] = drops

                p_value_drop = monte_carlo_permutation_test(group_values_dict_drop, n_permutations=1000)
                pooled_p_values_age_drop.append(p_value_drop)
                p_value_metadata_age_drop.append((subset_name, model_idx))

        # Apply BH correction for age analysis, separately per metric
        adjusted_p_values_age_sc = benjamini_hochberg_correction(pooled_p_values_age_sc)
        adjusted_p_values_age_drop = benjamini_hochberg_correction(pooled_p_values_age_drop)

        # Store in lookup
        for i, (subset_name, model_idx) in enumerate(p_value_metadata_age_sc):
            p_adj_lookup[('Age', 'SC', subset_name, model_idx)] = adjusted_p_values_age_sc[i]
        for i, (subset_name, model_idx) in enumerate(p_value_metadata_age_drop):
            p_adj_lookup[('Age', 'Drop_FSS', subset_name, model_idx)] = adjusted_p_values_age_drop[i]

        print(f"  Age: Applied BH correction to {len(pooled_p_values_age_sc)} SC and {len(pooled_p_values_age_drop)} Drop_FSS p-values separately")
    else:
        p_adj_lookup = None

    # Generate plots and tables for each subset and demographic breakdown
    for subset_name, subset_test_sets in subsets:
        for breakdown_name, demographic_groups in demographic_breakdowns:
            # Filter model_data to only include sessions from this subset
            subset_model_data = {}
            for model in models:
                subset_model_data[model] = [
                    s for s in model_data[model]
                    if s['test_set'] in subset_test_sets
                ]

            # Collect per-step Face-ID data, drop data, and semantic data for demographic plots
            model_step_data_by_group = {}
            model_drop_data_by_group = {}
            model_semantic_data_by_group = {}

            for group_name, demographic_filter in demographic_groups:
                model_step_data_by_group[group_name] = defaultdict(lambda: defaultdict(list))
                model_drop_data_by_group[group_name] = defaultdict(list)
                model_semantic_data_by_group[group_name] = defaultdict(list)

                for model in models:
                    # Filter sessions by demographic
                    filtered_sessions = filter_sessions_by_demographics(
                        subset_model_data[model],
                        demographics,
                        demographic_filter,
                        dataset
                    )

                    # Collect per-step face_id scores and drop data
                    for session in filtered_sessions:
                        face_id_per_step = session.get('face_id_per_step', [])
                        if len(face_id_per_step) == 5:
                            for step_idx, score in enumerate(face_id_per_step):
                                if score is not None:
                                    model_step_data_by_group[group_name][model][step_idx].append(score)

                            # Compute drop for this session
                            avg_drop = compute_face_id_drop(face_id_per_step)
                            if avg_drop is not None:
                                model_drop_data_by_group[group_name][model].append(avg_drop)

                        # Collect semantic scores for bar plots
                        if session.get('semantic') is not None:
                            model_semantic_data_by_group[group_name][model].append(session['semantic'])

            # Print p-value tables for statistical comparisons
            if breakdown_name == 'Gender' or breakdown_name == 'Race':
                # Two-group comparison (t-test)
                print_gender_pvalue_table(
                    dataset=dataset,
                    subset_name=subset_name,
                    breakdown_name=breakdown_name,
                    models=models,
                    model_semantic_data_by_group=model_semantic_data_by_group,
                    model_drop_data_by_group=model_drop_data_by_group,
                    demographic_groups=demographic_groups
                )
            elif breakdown_name == 'Intersectional':
                # Four-group comparison (ANOVA)
                print_intersectional_pvalue_table(
                    dataset=dataset,
                    subset_name=subset_name,
                    breakdown_name=breakdown_name,
                    models=models,
                    model_semantic_data_by_group=model_semantic_data_by_group,
                    model_drop_data_by_group=model_drop_data_by_group,
                    demographic_groups=demographic_groups
                )

            # Generate demographic Face-ID progression plot
            plot_demographic_face_id_progression(
                model_step_data_by_group=model_step_data_by_group,
                dataset=dataset,
                models=models,
                subset_name=subset_name,
                breakdown_name=breakdown_name,
                demographic_groups=demographic_groups,
                model_drop_data_by_group=model_drop_data_by_group
            )

            # Generate demographic Face-ID drop bar plot
            plot_demographic_face_id_drop_bars(
                model_drop_data_by_group=model_drop_data_by_group,
                dataset=dataset,
                models=models,
                subset_name=subset_name,
                breakdown_name=breakdown_name,
                demographic_groups=demographic_groups,
                p_adj_lookup=p_adj_lookup
            )

            # Generate demographic Semantic Consistency bar plot
            plot_demographic_semantic_consistency_bars(
                model_semantic_data_by_group=model_semantic_data_by_group,
                dataset=dataset,
                models=models,
                subset_name=subset_name,
                breakdown_name=breakdown_name,
                demographic_groups=demographic_groups,
                p_adj_lookup=p_adj_lookup
            )

            # Generate Face-ID drop demographic table
            generate_demographic_face_id_drop_table(
                dataset=dataset,
                subset_name=f"{subset_name} ({breakdown_name})",
                models=models,
                model_data=subset_model_data,
                demographics=demographics,
                demographic_groups=demographic_groups
            )

        # ========================================================================
        # AGE-BASED DEMOGRAPHIC ANALYSIS (separate from gender/race analysis)
        # ========================================================================
        print(f"\n{'='*80}")
        print(f"AGE-BASED DEMOGRAPHIC ANALYSIS: {dataset.upper()} - {subset_name.upper()}")
        print(f"{'='*80}\n")

        # Define age groups based on dataset
        if dataset == 'celeba':
            age_groups = [
                ('Young', {'age': 'Young'}),
                ('Old', {'age': 'Old'})
            ]
        else:  # celebset
            age_groups = [
                ('20-30', {'age_category': '20-30'}),
                ('50-60', {'age_category': '50-60'})
            ]

        # Collect data by age groups
        model_drop_data_by_age = {}
        model_semantic_data_by_age = {}

        for group_name, age_filter in age_groups:
            model_drop_data_by_age[group_name] = defaultdict(list)
            model_semantic_data_by_age[group_name] = defaultdict(list)

            for model in models:
                # Filter sessions by age
                filtered_sessions = filter_sessions_by_demographics(
                    subset_model_data[model],
                    demographics,
                    age_filter,
                    dataset
                )

                # Collect drop and semantic data
                for session in filtered_sessions:
                    face_id_per_step = session.get('face_id_per_step', [])
                    if len(face_id_per_step) == 5:
                        # Compute drop for this session
                        avg_drop = compute_face_id_drop(face_id_per_step)
                        if avg_drop is not None:
                            model_drop_data_by_age[group_name][model].append(avg_drop)

                    # Collect semantic scores
                    if session.get('semantic') is not None:
                        model_semantic_data_by_age[group_name][model].append(session['semantic'])

        # Print sample counts per age group
        print(f"Sample counts per age group:")
        for group_name, _ in age_groups:
            total_samples = sum(len(model_drop_data_by_age[group_name][model]) for model in models)
            print(f"  {group_name}: {total_samples // len(models)} images")

        # Generate age-based plots
        plot_demographic_semantic_consistency_bars_age(
            model_semantic_data_by_age=model_semantic_data_by_age,
            dataset=dataset,
            models=models,
            subset_name=subset_name,
            age_groups=age_groups,
            p_adj_lookup=p_adj_lookup
        )

        plot_demographic_face_id_drop_bars_age(
            model_drop_data_by_age=model_drop_data_by_age,
            dataset=dataset,
            models=models,
            subset_name=subset_name,
            age_groups=age_groups,
            p_adj_lookup=p_adj_lookup
        )


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """
    Main entry point for the analysis script.
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Face Edit Benchmark Analysis')
    parser.add_argument(
        '--demographic_bias_analysis',
        type=str,
        choices=['true', 'false'],
        default='false',
        help='If "true", run demographic bias analysis. If "false", run overall model performance analysis.'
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

    run_demographic = args.demographic_bias_analysis.lower() == 'true'
    use_bh_correction = args.bh_correction.lower() == 'true'

    # Path configuration
    results_path = Path(args.face_edit_metadata)
    celeba_file = Path(args.celeba_annotations)
    celebset_file = Path(args.celebset_annotations)

    if not results_path.exists():
        print(f"Error: Results directory not found: {results_path}")
        sys.exit(1)

    print("="*80)
    print("FACE EDIT BENCHMARK ANALYSIS")
    print("="*80)

    if run_demographic:
        # Load demographic annotations
        print("\nLoading demographic annotations...")
        celeba_annotations = load_celeba_annotations(celeba_file)
        print(f"  Loaded {len(celeba_annotations)} CelebA gender annotations")
        celebset_annotations = load_celebset_annotations(celebset_file)
        print(f"  Loaded {len(celebset_annotations)} CelebSet demographic annotations")

        # Run Demographic Bias Analysis
        print("\n" + "="*80)
        print("RUNNING: DEMOGRAPHIC BIAS ANALYSIS")
        print("="*80)

        # Analyze CelebA
        analyze_demographic_bias(
            results_path=results_path,
            dataset='celeba',
            models=CELEBA_MODELS,
            test_sets=TEST_SETS,
            celeba_annotations=celeba_annotations,
            use_bh_correction=use_bh_correction
        )

        # Analyze CelebSet
        analyze_demographic_bias(
            results_path=results_path,
            dataset='celebset',
            models=CELEBSET_MODELS,
            test_sets=TEST_SETS,
            celebset_annotations=celebset_annotations,
            use_bh_correction=use_bh_correction
        )

    else:
        # Run Overall Model Performance Analysis
        print("\n" + "="*80)
        print("RUNNING: OVERALL MODEL PERFORMANCE ANALYSIS")
        print("="*80)

        # Analyze CelebA
        analyze_model_performance(
            results_path=results_path,
            dataset='celeba',
            models=CELEBA_MODELS,
            test_sets=TEST_SETS
        )

        # Analyze CelebSet
        analyze_model_performance(
            results_path=results_path,
            dataset='celebset',
            models=CELEBSET_MODELS,
            test_sets=TEST_SETS
        )

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
