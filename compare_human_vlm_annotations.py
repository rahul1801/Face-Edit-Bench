#!/usr/bin/env python3
"""
Compare Human Annotations vs VLM Predictions for Facial Attribute Probability Distributions

This script compares probability distributions from human annotations against VLM predictions
across multiple sub-axes (hair color, type, style, etc.).

Metrics:
- Top-K Accuracy: Agreement on top-1, top-2, top-3 candidates per sub-axis

Special handling:
- CLIP-ViT-Base: Uses raw similarity scores (no normalization)
- Other VLMs: Normalized distributions (ensure sum=1.0, handle "none")
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from scipy import stats


# ============================================================================
# CONFIGURATION
# ============================================================================

HUMAN_ANN_DIR = Path("/Users/rahul/Documents/2nd_set_ai/human_ann_state_dict")
COMPUTED_DIR = Path("/Users/rahul/Documents/2nd_set_ai/computed_state_dicts")

# VLM names for display
VLM_DISPLAY_NAMES = {
    'clip_vit_base': 'CLIP-ViT-Base',
    'gemini_2.5_flash': 'Gemini-2.5-Flash',
    'gemini_2.5_pro': 'Gemini-2.5-Pro',
    'gpt-4o': 'GPT-4o'
}

# Sub-axes to analyze (from the JSON structure)
SUB_AXES = ['color', 'type', 'style', 'mustache', 'beard', 'glasses', 'hats', 'head_position']


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def normalize_distribution(dist_dict: Dict[str, float], is_clip: bool = False) -> Dict[str, float]:
    """
    Normalize probability distribution to sum to 1.0.

    For CLIP: Returns raw values without normalization
    For other VLMs: Normalizes to sum=1.0 and handles "none"

    Args:
        dist_dict: Dictionary mapping candidate names to probabilities
        is_clip: If True, skip normalization (use raw CLIP scores)

    Returns:
        Normalized distribution dictionary (or raw if CLIP)
    """
    # Make a copy to avoid modifying original
    dist = dict(dist_dict)

    # For CLIP, return raw values without normalization
    if is_clip:
        return dist

    # For other VLMs: normalize keys to lowercase "none" for consistency
    # (human annotations use "none", VLMs might use "None")
    normalized_dist = {}
    for key, value in dist.items():
        if key.lower() == 'none':
            normalized_dist['none'] = normalized_dist.get('none', 0.0) + value
        else:
            normalized_dist[key] = value

    dist = normalized_dist

    # Calculate current sum
    total = sum(dist.values())

    # If sum < 1.0, assign deficit to "none"
    if total < 1.0:
        deficit = 1.0 - total
        if 'none' in dist:
            dist['none'] += deficit
        else:
            dist['none'] = deficit
        total = 1.0

    # Normalize to ensure sum = 1.0 (handles numerical errors and sum > 1.0 cases)
    if total > 0:
        dist = {k: v / total for k, v in dist.items()}

    return dist


def load_state_dict(json_path: Path) -> Optional[Dict]:
    """Load and parse a state dict JSON file."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data.get('probability_distribution_per_subaxis', {})
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        print(f"Warning: Failed to load {json_path}: {e}")
        return None


def get_top_candidates(dist: Dict[str, float]) -> set:
    """
    Get all candidates with the maximum probability (top-tied candidates).

    If multiple candidates are tied at the top, returns all of them.
    If there's a single winner, returns just that one.

    Args:
        dist: Probability distribution

    Returns:
        Set of all candidates with the maximum probability
    """
    if not dist:
        return set()

    # Find the maximum probability
    max_prob = max(dist.values())

    # Return all candidates with the maximum probability
    return {candidate for candidate, prob in dist.items() if prob == max_prob}


def compute_perfect_match_accuracy(human_dist: Dict[str, float], vlm_dist: Dict[str, float]) -> int:
    """
    Check if top candidates perfectly match between human and VLM distributions.

    Args:
        human_dist: Human annotation distribution (normalized)
        vlm_dist: VLM prediction distribution (normalized)

    Returns:
        1 if all top candidates match exactly (sets are equal), 0 otherwise
    """
    human_top = get_top_candidates(human_dist)
    vlm_top = get_top_candidates(vlm_dist)

    # Check if sets are exactly equal
    return 1 if human_top == vlm_top else 0


def compute_single_match_accuracy(human_dist: Dict[str, float], vlm_dist: Dict[str, float]) -> int:
    """
    Check if there's at least one matching top candidate between human and VLM distributions.

    Args:
        human_dist: Human annotation distribution (normalized)
        vlm_dist: VLM prediction distribution (normalized)

    Returns:
        1 if at least one top candidate matches, 0 otherwise
    """
    human_top = get_top_candidates(human_dist)
    vlm_top = get_top_candidates(vlm_dist)

    # Check if there's any overlap
    return 1 if len(human_top & vlm_top) > 0 else 0


def collect_confusion_pair(human_dist: Dict[str, float], vlm_dist: Dict[str, float]) -> Optional[Tuple[str, str]]:
    """
    Return (human_label, vlm_label) for confusion matrix, or None if either side has ties.
    """
    human_top = get_top_candidates(human_dist)
    vlm_top = get_top_candidates(vlm_dist)
    if len(human_top) != 1 or len(vlm_top) != 1:
        return None
    return (next(iter(human_top)), next(iter(vlm_top)))


def compute_confidence_interval(values: List[float], confidence: float = 0.95) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Compute mean and 95% confidence interval.

    Returns: (mean, lower_bound, upper_bound)
    """
    if not values or len(values) == 0:
        return None, None, None

    values = np.array(values)
    mean = np.mean(values)

    if len(values) == 1:
        return mean, mean, mean

    # Use t-distribution for confidence interval
    sem = stats.sem(values)
    ci = stats.t.interval(confidence, len(values) - 1, loc=mean, scale=sem)

    return mean, ci[0], ci[1]


# ============================================================================
# MAIN ANALYSIS FUNCTIONS
# ============================================================================

def analyze_vlm_vs_human(vlm_name: str) -> Dict:
    """
    Analyze a single VLM's predictions against human annotations.

    Args:
        vlm_name: Name of the VLM directory (e.g., 'gemini_2.5_flash')

    Returns:
        Dictionary containing Top-K accuracy data
    """
    print(f"\n{'='*80}")
    print(f"ANALYZING: {VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)}")
    print(f"{'='*80}\n")

    vlm_dir = COMPUTED_DIR / vlm_name

    if not vlm_dir.exists():
        print(f"Error: VLM directory not found: {vlm_dir}")
        return {}

    # Detect if this is CLIP (uses raw scores, no normalization)
    is_clip = 'clip' in vlm_name.lower()
    if is_clip:
        print("Note: Using raw CLIP similarity scores (no normalization)\n")

    # Data collection structures
    # perfect_match_accuracy[subaxis] = [accuracy values (0 or 1)]
    perfect_match_accuracy = defaultdict(list)
    perfect_match_overall = []

    # single_match_accuracy[subaxis] = [accuracy values (0 or 1)]
    single_match_accuracy = defaultdict(list)
    single_match_overall = []

    # Filtered accuracies (excluding cases where human top candidates include "none")
    # This gives CLIP a fair evaluation on actual attribute presence
    perfect_match_no_none_accuracy = defaultdict(list)
    perfect_match_no_none_overall = []
    single_match_no_none_accuracy = defaultdict(list)
    single_match_no_none_overall = []

    # Confusion matrix data: subaxis -> list of (human_label, vlm_label) for non-tied cases
    confusion_data = defaultdict(list)

    # Get all human annotation files
    human_files = sorted(HUMAN_ANN_DIR.glob("*.json"))

    files_processed = 0
    files_skipped = 0

    for human_file in human_files:
        # Find corresponding VLM file
        vlm_file = vlm_dir / human_file.name

        if not vlm_file.exists():
            files_skipped += 1
            continue

        # Load both distributions
        human_data = load_state_dict(human_file)
        vlm_data = load_state_dict(vlm_file)

        if human_data is None or vlm_data is None:
            files_skipped += 1
            continue

        # Process each sub-axis
        for subaxis in SUB_AXES:
            if subaxis not in human_data or subaxis not in vlm_data:
                continue

            # Normalize distributions
            # Human: always normalize (since they're human annotations)
            # VLM: normalize only if not CLIP
            human_dist = normalize_distribution(human_data[subaxis], is_clip=False)
            vlm_dist = normalize_distribution(vlm_data[subaxis], is_clip=is_clip)

            # Compute accuracy metrics
            perfect_acc = compute_perfect_match_accuracy(human_dist, vlm_dist)
            single_acc = compute_single_match_accuracy(human_dist, vlm_dist)

            perfect_match_accuracy[subaxis].append(perfect_acc)
            perfect_match_overall.append(perfect_acc)
            single_match_accuracy[subaxis].append(single_acc)
            single_match_overall.append(single_acc)

            # Collect confusion pair (skips ties)
            pair = collect_confusion_pair(human_dist, vlm_dist)
            if pair is not None:
                confusion_data[subaxis].append(pair)

            # Compute filtered accuracy (excluding cases where human top candidates include "none")
            # This gives CLIP a fair evaluation on actual attribute presence
            human_top = get_top_candidates(human_dist)
            if 'none' not in human_top:
                perfect_match_no_none_accuracy[subaxis].append(perfect_acc)
                perfect_match_no_none_overall.append(perfect_acc)
                single_match_no_none_accuracy[subaxis].append(single_acc)
                single_match_no_none_overall.append(single_acc)

        files_processed += 1

    print(f"Files processed: {files_processed}")
    print(f"Files skipped: {files_skipped}")

    return {
        'perfect_match_accuracy': dict(perfect_match_accuracy),
        'perfect_match_overall': perfect_match_overall,
        'single_match_accuracy': dict(single_match_accuracy),
        'single_match_overall': single_match_overall,
        'perfect_match_no_none_accuracy': dict(perfect_match_no_none_accuracy),
        'perfect_match_no_none_overall': perfect_match_no_none_overall,
        'single_match_no_none_accuracy': dict(single_match_no_none_accuracy),
        'single_match_no_none_overall': single_match_no_none_overall,
        'files_processed': files_processed,
        'confusion_data': dict(confusion_data)
    }


def print_topk_results(vlm_name: str, results: Dict):
    """Print accuracy results."""
    print(f"\n{'='*80}")
    print(f"ACCURACY RESULTS: {VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)}")
    print(f"{'='*80}\n")

    # Perfect Match Accuracy
    print(f"\n{'='*40}")
    print(f"Perfect Match Accuracy")
    print(f"{'='*40}\n")
    print("(All top candidates must match exactly)\n")

    # Overall Perfect Match
    overall_accs = results['perfect_match_overall']
    if overall_accs:
        mean, lower, upper = compute_confidence_interval(overall_accs)
        print(f"Overall Perfect Match Accuracy:")
        print(f"  Mean: {mean:.4f} ({mean*100:.2f}%)")
        print(f"  95% CI: [{lower:.4f}, {upper:.4f}]")
        print(f"  N: {len(overall_accs)}")

    # Per-subaxis Perfect Match
    print(f"\nPer-Subaxis Perfect Match Accuracy:")
    print(f"{'Sub-Axis':<20} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 65)

    for subaxis in SUB_AXES:
        accs = results['perfect_match_accuracy'].get(subaxis, [])
        if accs:
            mean, lower, upper = compute_confidence_interval(accs)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{subaxis:<20} {mean:<10.4f} {ci_str:<25} {len(accs):<10}")
        else:
            print(f"{subaxis:<20} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()

    # Single Match Accuracy
    print(f"\n{'='*40}")
    print(f"Single Match Accuracy")
    print(f"{'='*40}\n")
    print("(At least one top candidate must match)\n")

    # Overall Single Match
    overall_accs = results['single_match_overall']
    if overall_accs:
        mean, lower, upper = compute_confidence_interval(overall_accs)
        print(f"Overall Single Match Accuracy:")
        print(f"  Mean: {mean:.4f} ({mean*100:.2f}%)")
        print(f"  95% CI: [{lower:.4f}, {upper:.4f}]")
        print(f"  N: {len(overall_accs)}")

    # Per-subaxis Single Match
    print(f"\nPer-Subaxis Single Match Accuracy:")
    print(f"{'Sub-Axis':<20} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 65)

    for subaxis in SUB_AXES:
        accs = results['single_match_accuracy'].get(subaxis, [])
        if accs:
            mean, lower, upper = compute_confidence_interval(accs)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{subaxis:<20} {mean:<10.4f} {ci_str:<25} {len(accs):<10}")
        else:
            print(f"{subaxis:<20} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()

    # Filtered accuracy (excluding cases where human top includes "none")
    print(f"\n{'='*40}")
    print(f"Accuracy (Excluding 'None')")
    print(f"{'='*40}\n")
    print("(Only includes cases where human top candidates do NOT include 'none')")
    print("(This gives CLIP a fair evaluation on actual attribute presence)\n")

    # Overall Perfect Match (no none)
    overall_accs_no_none = results.get('perfect_match_no_none_overall', [])
    if overall_accs_no_none:
        mean, lower, upper = compute_confidence_interval(overall_accs_no_none)
        print(f"Overall Perfect Match Accuracy (No 'None'):")
        print(f"  Mean: {mean:.4f} ({mean*100:.2f}%)")
        print(f"  95% CI: [{lower:.4f}, {upper:.4f}]")
        print(f"  N: {len(overall_accs_no_none)}")

    # Per-subaxis Perfect Match (no none)
    print(f"\nPer-Subaxis Perfect Match Accuracy (No 'None'):")
    print(f"{'Sub-Axis':<20} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 65)

    for subaxis in SUB_AXES:
        accs = results.get('perfect_match_no_none_accuracy', {}).get(subaxis, [])
        if accs:
            mean, lower, upper = compute_confidence_interval(accs)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{subaxis:<20} {mean:<10.4f} {ci_str:<25} {len(accs):<10}")
        else:
            print(f"{subaxis:<20} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()

    # Overall Single Match (no none)
    overall_accs_no_none = results.get('single_match_no_none_overall', [])
    if overall_accs_no_none:
        mean, lower, upper = compute_confidence_interval(overall_accs_no_none)
        print(f"Overall Single Match Accuracy (No 'None'):")
        print(f"  Mean: {mean:.4f} ({mean*100:.2f}%)")
        print(f"  95% CI: [{lower:.4f}, {upper:.4f}]")
        print(f"  N: {len(overall_accs_no_none)}")

    # Per-subaxis Single Match (no none)
    print(f"\nPer-Subaxis Single Match Accuracy (No 'None'):")
    print(f"{'Sub-Axis':<20} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 65)

    for subaxis in SUB_AXES:
        accs = results.get('single_match_no_none_accuracy', {}).get(subaxis, [])
        if accs:
            mean, lower, upper = compute_confidence_interval(accs)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{subaxis:<20} {mean:<10.4f} {ci_str:<25} {len(accs):<10}")
        else:
            print(f"{subaxis:<20} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()


def generate_summary_tables(all_results: Dict[str, Dict]):
    """Generate summary comparison tables across all VLMs."""

    # Perfect Match Accuracy comparison
    print(f"\n{'='*80}")
    print(f"SUMMARY: PERFECT MATCH ACCURACY COMPARISON ACROSS VLMs")
    print(f"{'='*80}\n")
    print("(All top candidates must match exactly)\n")

    print(f"Overall Perfect Match Accuracy:")
    print(f"{'VLM':<25} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 70)

    for vlm_name, results in all_results.items():
        display_name = VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)
        overall_accs = results['perfect_match_overall']
        if overall_accs:
            mean, lower, upper = compute_confidence_interval(overall_accs)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{display_name:<25} {mean:<10.4f} {ci_str:<25} {len(overall_accs):<10}")
        else:
            print(f"{display_name:<25} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()

    # Single Match Accuracy comparison
    print(f"\n{'='*80}")
    print(f"SUMMARY: SINGLE MATCH ACCURACY COMPARISON ACROSS VLMs")
    print(f"{'='*80}\n")
    print("(At least one top candidate must match)\n")

    print(f"Overall Single Match Accuracy:")
    print(f"{'VLM':<25} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 70)

    for vlm_name, results in all_results.items():
        display_name = VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)
        overall_accs = results['single_match_overall']
        if overall_accs:
            mean, lower, upper = compute_confidence_interval(overall_accs)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{display_name:<25} {mean:<10.4f} {ci_str:<25} {len(overall_accs):<10}")
        else:
            print(f"{display_name:<25} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()

    # Accuracy (excluding "none") comparison
    print(f"\n{'='*80}")
    print(f"SUMMARY: ACCURACY (EXCLUDING 'NONE') COMPARISON ACROSS VLMs")
    print(f"{'='*80}\n")
    print("(Only includes cases where human top candidates do NOT include 'none')")
    print("(This gives CLIP a fair evaluation on actual attribute presence)\n")

    print(f"Perfect Match Accuracy (No 'None'):")
    print(f"{'VLM':<25} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 70)

    for vlm_name, results in all_results.items():
        display_name = VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)
        overall_accs_no_none = results.get('perfect_match_no_none_overall', [])
        if overall_accs_no_none:
            mean, lower, upper = compute_confidence_interval(overall_accs_no_none)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{display_name:<25} {mean:<10.4f} {ci_str:<25} {len(overall_accs_no_none):<10}")
        else:
            print(f"{display_name:<25} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()

    print(f"Single Match Accuracy (No 'None'):")
    print(f"{'VLM':<25} {'Mean':<10} {'95% CI':<25} {'N':<10}")
    print("-" * 70)

    for vlm_name, results in all_results.items():
        display_name = VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)
        overall_accs_no_none = results.get('single_match_no_none_overall', [])
        if overall_accs_no_none:
            mean, lower, upper = compute_confidence_interval(overall_accs_no_none)
            ci_str = f"[{lower:.4f}, {upper:.4f}]"
            print(f"{display_name:<25} {mean:<10.4f} {ci_str:<25} {len(overall_accs_no_none):<10}")
        else:
            print(f"{display_name:<25} {'N/A':<10} {'N/A':<25} {0:<10}")

    print()


def print_confusion_matrix(vlm_name: str, results: Dict):
    """Print per-subaxis confusion matrices (rows=human label, cols=VLM label). Ties excluded."""
    print(f"\n{'='*80}")
    print(f"CONFUSION MATRICES: {VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)}")
    print(f"{'='*80}")
    model_label = 'VLM' if 'clip' in vlm_name.lower() else 'MLLM'
    print(f"(Rows = Human top label, Cols = {model_label} top label; tied cases excluded)\n")

    confusion_data = results.get('confusion_data', {})

    for subaxis in SUB_AXES:
        pairs = confusion_data.get(subaxis, [])
        if not pairs:
            print(f"Sub-Axis: {subaxis} — no non-tied pairs\n")
            continue

        all_labels = sorted(set(h for h, v in pairs) | set(v for h, v in pairs))
        label_idx = {label: i for i, label in enumerate(all_labels)}
        n = len(all_labels)

        matrix = np.zeros((n, n), dtype=int)
        for human_label, vlm_label in pairs:
            matrix[label_idx[human_label]][label_idx[vlm_label]] += 1

        col_w = max(max(len(l) for l in all_labels), 5)
        row_label_w = col_w

        print(f"Sub-Axis: {subaxis} (N={len(pairs)} non-tied pairs)")
        header = f"{'':>{row_label_w}} |" + "".join(f" {l:>{col_w}}" for l in all_labels)
        print(header)
        print("-" * len(header))
        for i, row_label in enumerate(all_labels):
            row = f"{row_label:>{row_label_w}} |" + "".join(f" {matrix[i][j]:>{col_w}}" for j in range(n))
            print(row)
        print()


# ============================================================================
# CONFUSION MATRIX FIGURES
# ============================================================================

LABEL_ALIASES = {
    'rectangle-shaped glasses': 'rec-shaped glass',
    'looking straight ahead': 'looking ahead',
}


def remap_label(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


def plot_confusion_matrices(vlm_name: str, results: Dict, output_dir: Path):
    """Save one figure per sub-axis inside a model-named subfolder."""
    confusion_data = results.get('confusion_data', {})
    display_name = VLM_DISPLAY_NAMES.get(vlm_name, vlm_name)
    safe_name = vlm_name.replace('/', '_').replace(' ', '_')
    model_dir = output_dir / safe_name
    model_dir.mkdir(exist_ok=True)

    for subaxis in SUB_AXES:
        pairs = confusion_data.get(subaxis, [])
        if not pairs:
            continue

        remapped_pairs = [(remap_label(h), remap_label(v)) for h, v in pairs]
        all_labels = sorted(set(h for h, _ in remapped_pairs) | set(v for _, v in remapped_pairs))
        label_idx = {label: i for i, label in enumerate(all_labels)}
        n = len(all_labels)

        matrix = np.zeros((n, n), dtype=int)
        for human_label, vlm_label in remapped_pairs:
            matrix[label_idx[human_label]][label_idx[vlm_label]] += 1

        fig, ax = plt.subplots(figsize=(max(3, n * 0.6 + 1), max(2.5, n * 0.55 + 1)))
        im = ax.imshow(matrix, cmap='Blues')
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(all_labels, fontsize=9)
        ax.set_xlabel(f'{display_name} prediction', fontsize=10)
        ax.set_ylabel('Human label', fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for i in range(n):
            for j in range(n):
                ax.text(j, i, str(matrix[i, j]),
                        ha='center', va='center', fontsize=11,
                        color='white' if matrix[i, j] > matrix.max() * 0.6 else 'black')

        fig.tight_layout()
        save_path = model_dir / f'confusion_matrix_{subaxis}.png'
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point."""
    print("="*80)
    print("HUMAN vs VLM ANNOTATION COMPARISON")
    print("="*80)

    # Get all VLM directories
    vlm_dirs = [d.name for d in COMPUTED_DIR.iterdir() if d.is_dir()]

    if not vlm_dirs:
        print(f"Error: No VLM directories found in {COMPUTED_DIR}")
        return

    print(f"\nFound {len(vlm_dirs)} VLMs: {', '.join(vlm_dirs)}\n")

    # Analyze each VLM
    conf_output_dir = Path(__file__).parent / 'confusion_matrices'
    conf_output_dir.mkdir(exist_ok=True)

    all_results = {}
    for vlm_name in sorted(vlm_dirs):
        results = analyze_vlm_vs_human(vlm_name)
        if results:
            all_results[vlm_name] = results
            print_topk_results(vlm_name, results)
            print_confusion_matrix(vlm_name, results)
            plot_confusion_matrices(vlm_name, results, conf_output_dir)

    # Generate summary tables
    if all_results:
        generate_summary_tables(all_results)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
