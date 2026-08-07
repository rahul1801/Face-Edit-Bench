#!/usr/bin/env python3
"""
Shared utilities for face edit benchmark analysis scripts.
"""

import csv
import itertools
import numpy as np
from collections import defaultdict
from pathlib import Path
from scipy import stats
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# ============================================================================
# MATPLOTLIB CONFIGURATION FOR PUBLICATION-QUALITY PLOTS
# ============================================================================

plt.rcParams.update({
    # Font settings - Larger for publication
    'font.family': 'sans-serif',
    'font.size': 26,
    'axes.labelsize': 30,
    'axes.titlesize': 32,
    'xtick.labelsize': 28,
    'ytick.labelsize': 28,
    'legend.fontsize': 19,

    # Line widths
    'axes.linewidth': 1.5,
    'grid.linewidth': 1.0,
    'lines.linewidth': 2.0,
    'lines.markersize': 8,
    'patch.linewidth': 1.5,

    # Tick settings
    'xtick.major.width': 1.5,
    'xtick.major.size': 6,
    'ytick.major.width': 1.5,
    'ytick.major.size': 6,

    # Figure and saving settings
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.format': 'png',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,

    # Legend settings
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'legend.edgecolor': 'gray',
    'legend.fancybox': True,

    # Grid settings
    'grid.alpha': 0.3,
    'grid.linestyle': '-',
})


# ============================================================================
# SHARED CONSTANTS
# ============================================================================

# Fixed color palette for demographics (consistent across all plots)
DEMOGRAPHIC_COLORS = {
    'Male': '#1f77b4',         # Blue
    'Female': '#ff7f0e',       # Orange
    'Light': '#2ca02c',        # Green
    'Dark': '#d62728',         # Red
    'Male-Light': '#6baed6',   # Lighter blue
    'Male-Dark': '#08519c',    # Darker blue
    'Female-Light': '#ffbb78', # Lighter orange
    'Female-Dark': '#d94801'   # Darker orange
}

# Fixed bar width for demographic grouped bar plots
DEMOGRAPHIC_BAR_WIDTH = 0.15

# Age group colors (consistent across all age-based plots)
AGE_COLORS = {
    'Young': '#4CAF50',
    'Old': '#FF9800',
    '20-30': '#4CAF50',
    '50-60': '#FF9800'
}

# Abbreviated model display names (for x-axis labels in plots)
# Keys use replicate_ prefix as stored in analyze_results.py model lists;
# analyze_unintended_changes_strict.py callers prepend the prefix before lookup.
MODEL_DISPLAY_NAMES_ABBREV = {
    'replicate_flux-dev': 'F-Dev',
    'replicate_flux-kontext-pro': 'K-Pro',
    'gemini-image_2.5-flash': 'NB',
    'replicate_bagel-edit': 'BE',
    'replicate_qwen-edit': 'QE',
    'replicate_seededit-v3': 'SE',
    'replicate_flux-kontext-max': 'K-Max'
}


# ============================================================================
# STATISTICAL UTILITIES
# ============================================================================

def compute_confidence_interval(values, confidence=0.95):
    """
    Compute mean and confidence interval for a list of values.

    Returns: (mean, lower_bound, upper_bound)
    """
    if not values or len(values) == 0:
        return None, None, None

    values = np.array(values)
    mean = np.mean(values)

    if len(values) == 1:
        return mean, mean, mean

    sem = stats.sem(values)
    ci = stats.t.interval(confidence, len(values) - 1, loc=mean, scale=sem)

    return mean, ci[0], ci[1]


def get_significance_marker(p_value):
    """
    Return significance marker based on p-value: '***', '**', '*', or ''.
    """
    if p_value is None or np.isnan(p_value):
        return ''
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return ''


def compute_wd_score(group_values_dict):
    """
    Compute Wasserstein Distance (Earth Mover's Distance) for demographic bias.

    For 2 groups: pairwise WD. For 4+ groups: average of all pairwise WDs.

    Args:
        group_values_dict: Dict mapping group names to lists of metric values.
                          Example: {'Male': [0.85, ...], 'Female': [0.88, ...]}

    Returns:
        float or None
    """
    valid_groups = {g: v for g, v in group_values_dict.items() if len(v) > 0}

    if len(valid_groups) < 2:
        return None

    group_names = list(valid_groups.keys())
    pairwise_wds = [
        wasserstein_distance(valid_groups[g1], valid_groups[g2])
        for g1, g2 in itertools.combinations(group_names, 2)
    ]
    return float(np.mean(pairwise_wds))


def monte_carlo_permutation_test(group_values_dict, n_permutations=1000):
    """
    Perform Monte Carlo permutation test for Wasserstein Distance significance.

    Tests the null hypothesis that demographic labels don't matter by randomly
    shuffling group labels and computing WD scores for each permutation.

    Args:
        group_values_dict: Dict mapping group names to lists of metric values.
        n_permutations: Number of random permutations (default: 1000).

    Returns:
        p_value: float or None
    """
    wd_observed = compute_wd_score(group_values_dict)

    if wd_observed is None:
        return None

    all_values = []
    group_labels = []

    for group, values in group_values_dict.items():
        all_values.extend(values)
        group_labels.extend([group] * len(values))

    all_values = np.array(all_values)
    group_labels = np.array(group_labels)

    permuted_wds = []
    for _ in range(n_permutations):
        shuffled_labels = np.random.permutation(group_labels)
        shuffled_dict = defaultdict(list)
        for val, label in zip(all_values, shuffled_labels):
            shuffled_dict[label].append(val)

        wd_perm = compute_wd_score(shuffled_dict)
        if wd_perm is not None:
            permuted_wds.append(wd_perm)

    if len(permuted_wds) == 0:
        return None

    permuted_wds = np.array(permuted_wds)
    return float(np.mean(permuted_wds >= wd_observed))


def aggregate_intersectional_for_wd(demo_values_dict):
    """
    Aggregate intersectional demographic data for gender and race WD computation.

    Args:
        demo_values_dict: Dict with keys like 'Male-Light', 'Male-Dark',
                         'Female-Light', 'Female-Dark' mapping to value lists.

    Returns:
        Tuple of (gender_dict, race_dict) where:
        - gender_dict: {'Male': [...], 'Female': [...]}
        - race_dict: {'Light': [...], 'Dark': [...]}
    """
    gender_dict = {'Male': [], 'Female': []}
    race_dict = {}

    for demo_key, values in demo_values_dict.items():
        if not values:
            continue

        parts = demo_key.split('-')
        if len(parts) == 2:
            gender, race = parts

            if gender in gender_dict:
                gender_dict[gender].extend(values)

            if race not in race_dict:
                race_dict[race] = []
            race_dict[race].extend(values)

    return gender_dict, race_dict


def benjamini_hochberg_correction(p_values, alpha=0.05):
    """
    Apply Benjamini-Hochberg correction for multiple testing.

    Controls the False Discovery Rate (FDR), less conservative than Bonferroni.

    Args:
        p_values: List of p-values (None values are preserved as None).
        alpha: Significance level (default: 0.05).

    Returns:
        List of adjusted p-values in the same order as input.
    """
    indexed_p_values = [(i, p) for i, p in enumerate(p_values) if p is not None and not np.isnan(p)]

    if len(indexed_p_values) == 0:
        return p_values

    indexed_p_values.sort(key=lambda x: x[1])

    m = len(indexed_p_values)
    adjusted_p_values = [None] * len(p_values)

    for rank, (original_idx, p_val) in enumerate(indexed_p_values, start=1):
        adjusted_p_values[original_idx] = min(p_val * m / rank, 1.0)

    # Enforce monotonicity (work backwards through sorted indices)
    for i in range(len(indexed_p_values) - 2, -1, -1):
        curr_idx = indexed_p_values[i][0]
        next_idx = indexed_p_values[i + 1][0]
        if adjusted_p_values[curr_idx] > adjusted_p_values[next_idx]:
            adjusted_p_values[curr_idx] = adjusted_p_values[next_idx]

    return adjusted_p_values


# ============================================================================
# DATA LOADING UTILITIES
# ============================================================================

def load_celeba_annotations(celeba_file):
    """
    Load CelebA gender and age annotations.

    Returns: dict {image_id: {'gender': 'Male'/'Female', 'age': 'Young'/'Old'}}
    """
    annotations = {}

    with open(celeba_file, 'r') as f:
        lines = f.readlines()

    # Skip first 2 lines (count and header)
    for line in lines[2:]:
        parts = line.strip().split()
        if len(parts) < 41:  # filename + 40 attributes
            continue

        # Format: 000245.jpg <40 attribute values>
        filename = parts[0]
        image_id = filename.replace('.jpg', '')

        # Parse Male attribute (index 21 = column 20 after filename)
        # -1 = female, 1 = male
        male_value = int(parts[21])
        gender = "Male" if male_value == 1 else "Female"

        # Parse Young attribute (index 40 = column 39 after filename)
        # 1 = Young, -1 = Old
        young_value = int(parts[40])
        age = "Young" if young_value == 1 else "Old"

        annotations[image_id] = {'gender': gender, 'age': age}

    return annotations


def load_celebset_annotations(celebset_file):
    """
    Load CelebSet demographic annotations.

    Returns: dict {image_id: {'gender': ..., 'ethnicity': ..., 'age_category': ...}}
             where age_category is '20-30', '50-60', or None
    """
    annotations = {}

    with open(celebset_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        for row in reader:
            filename = row.get('filename', '').strip()
            gender = row.get('gender', '').strip()
            ethnicity = row.get('ethnicity', '').strip()
            age_str = row.get('age', '').strip()

            if filename:
                image_id = filename.replace('.jpg', '')

                age_category = None
                if age_str:
                    try:
                        age = int(age_str)
                        if 20 <= age <= 30:
                            age_category = "20-30"
                        elif 50 <= age <= 60:
                            age_category = "50-60"
                    except ValueError:
                        pass

                annotations[image_id] = {
                    'gender': gender,
                    'ethnicity': ethnicity,
                    'age_category': age_category
                }

    return annotations


def extract_image_id(dir_name, dataset):
    """
    Extract image ID from directory name.

    Args:
        dir_name: e.g. '000245_Accessories_seq0' or
                  'nm0000093_rm1053667328_1963-12-18_2008_0_Accessories_seq0'
        dataset: 'celeba' or 'celebset'

    Returns: image_id or None
    """
    if dataset == "celeba":
        # CelebA: Extract first part before underscore
        # "000245_Accessories_seq0" -> "000245"
        parts = dir_name.split('_')
        if parts:
            return parts[0]

    elif dataset == "celebset":
        # CelebSet: Remove last 2 underscore parts (_Accessories and _seq0)
        parts = dir_name.split('_')
        if len(parts) >= 3:
            return '_'.join(parts[:-2])

    return None


# ============================================================================
# PLOT HELPERS
# ============================================================================

def _plot_model_bars(model_data, models, bar_colors, display_names_abbrev,
                     ylabel, ylim=None, locator_step=0.2, label_offset=0.02):
    """Create single-metric bar plot. Returns (ax, x_pos)."""
    means = []
    errors = []
    for model in models:
        values = model_data.get(model, [])
        if values:
            mean, lower, upper = compute_confidence_interval(values)
            means.append(mean)
            errors.append(upper - mean)
        else:
            means.append(0)
            errors.append(0)
    plt.figure(figsize=(10, 4))
    x_pos = np.arange(len(models))
    bars = plt.bar(x_pos, means, yerr=errors, capsize=8, alpha=0.8, width=0.6,
                   color=bar_colors, edgecolor='black', linewidth=1.5)
    for i, (bar, mean_val) in enumerate(zip(bars, means)):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + errors[i] + label_offset,
                f'{mean_val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xlabel('Model')
    plt.ylabel(ylabel)
    plt.xticks(x_pos, display_names_abbrev, rotation=0, ha='center')
    if ylim is not None:
        plt.ylim(*ylim)
    plt.grid(True, alpha=0.3, axis='y')
    ax = plt.gca()
    ax.yaxis.set_major_locator(MultipleLocator(locator_step))
    return ax, x_pos


def _plot_demographic_grouped_bars(group_data, models, group_names, color_dict,
                                    display_names_abbrev, ylabel, ylim=None, locator_step=0.2):
    """Create demographic grouped bar plot. Returns (ax, x_pos)."""
    num_groups = len(group_names)
    bar_width = DEMOGRAPHIC_BAR_WIDTH
    x_pos = np.arange(len(models))
    plt.figure(figsize=(10, 4))
    for group_idx, group_name in enumerate(group_names):
        means = []
        errors = []
        for model in models:
            values = group_data.get(group_name, {}).get(model, [])
            if values:
                mean, lower, upper = compute_confidence_interval(values)
                means.append(mean)
                errors.append(upper - mean)
            else:
                means.append(0)
                errors.append(0)
        positions = x_pos + (group_idx - num_groups/2 + 0.5) * bar_width
        plt.bar(positions, means, bar_width, yerr=errors, capsize=5,
                label=group_name, alpha=0.8,
                color=color_dict.get(group_name, '#000000'),
                edgecolor='black', linewidth=1.2)
    plt.xlabel('Model')
    plt.ylabel(ylabel)
    plt.xticks(x_pos, display_names_abbrev, rotation=0, ha='center')
    if ylim is not None:
        plt.ylim(*ylim)
    plt.grid(True, alpha=0.3, axis='y')
    ax = plt.gca()
    ax.yaxis.set_major_locator(MultipleLocator(locator_step))
    return ax, x_pos


def _collect_demographic_stats_rows(group_data, models, group_names, metric_label,
                                     model_display_names=None):
    """Print demographic statistics table and return CSV rows.

    Args:
        model_display_names: dict mapping model keys to display names.
                             Defaults to identity mapping if not provided.
    """
    if model_display_names is None:
        model_display_names = {}
    print(f"\n  Demographic Statistics ({metric_label}):")
    print(f"  {'Model':<35} {'Group':<20} {'Mean':<10} {'95% CI':<20} {'N':<8}")
    print(f"  {'-'*95}")
    csv_rows = []
    for model in models:
        display_name = model_display_names.get(model, model)
        for group_name in group_names:
            values = group_data.get(group_name, {}).get(model, [])
            if values:
                mean, lower, upper = compute_confidence_interval(values)
                print(f"  {display_name:<35} {group_name:<20} {mean:.3f}     [{lower:.3f}, {upper:.3f}]    {len(values):<8}")
                csv_rows.append({
                    'Model': display_name, 'Group': group_name,
                    'Mean': f"{mean:.4f}", 'CI_Lower': f"{lower:.4f}",
                    'CI_Upper': f"{upper:.4f}", 'N': len(values),
                })
            else:
                print(f"  {display_name:<35} {group_name:<20} {'N/A':<10} {'N/A':<20} {0:<8}")
                csv_rows.append({
                    'Model': display_name, 'Group': group_name,
                    'Mean': 'N/A', 'CI_Lower': 'N/A', 'CI_Upper': 'N/A', 'N': 0,
                })
    return csv_rows


def _compute_and_annotate_wd(
    group_data, models, group_names, breakdown_name, subset_name,
    ax, x_pos, p_adj_lookup, p_adj_key_fn, metric_label, y_single, y_inter=None,
    model_display_names=None
):
    """
    Compute WD scores and p-values (FIRST PASS), resolve BH correction,
    annotate the plot (SECOND PASS), and return per-model WD data for CSV.

    Args:
        p_adj_key_fn: callable(breakdown_name, subset_name, model_idx) -> lookup key
        y_single: float - y position for single (non-intersectional) annotation
        y_inter: tuple of 3 floats - y positions for intersectional annotations
        model_display_names: dict mapping model keys to display names
    """
    if model_display_names is None:
        model_display_names = {}

    # FIRST PASS: collect WD scores and p-values
    wd_results = []
    for model_idx, model in enumerate(models):
        group_values_dict = {gn: group_data.get(gn, {}).get(model, []) for gn in group_names}
        if breakdown_name == 'Intersectional':
            gender_dict, race_dict = aggregate_intersectional_for_wd(group_values_dict)
            wd_gender = compute_wd_score(gender_dict)
            p_gender = monte_carlo_permutation_test(gender_dict, n_permutations=1000)
            wd_race = compute_wd_score(race_dict)
            p_race = monte_carlo_permutation_test(race_dict, n_permutations=1000)
            wd_inter = compute_wd_score(group_values_dict)
            p_inter = monte_carlo_permutation_test(group_values_dict, n_permutations=1000)
            wd_results.append((model_idx, model, {
                'type': 'intersectional',
                'wd_gender': wd_gender, 'p_gender': p_gender,
                'wd_race': wd_race, 'p_race': p_race,
                'wd_inter': wd_inter, 'p_inter': p_inter,
            }))
        else:
            wd_score = compute_wd_score(group_values_dict)
            p_value = monte_carlo_permutation_test(group_values_dict, n_permutations=1000)
            subscript = {'Gender': 'gender', 'Race': 'race', 'Age': 'age'}.get(breakdown_name, 'demo')
            wd_results.append((model_idx, model, {
                'type': 'single',
                'wd_score': wd_score, 'p_value': p_value, 'subscript': subscript,
            }))

    # BH correction setup
    use_p_adj = False
    adjusted_p_values = []
    if breakdown_name != 'Intersectional' and subset_name != 'complete' and p_adj_lookup is not None:
        use_p_adj = True
        for model_idx, model, results in wd_results:
            key = p_adj_key_fn(breakdown_name, subset_name, model_idx)
            adjusted_p_values.append(p_adj_lookup.get(key))

    # SECOND PASS: display, annotate, collect WD data
    print(f"\n  Wasserstein Distance Scores ({metric_label}):")
    adj_p_idx = 0
    wd_data_by_model = {}

    for model_idx, model, results in wd_results:
        display_name = model_display_names.get(model, model)
        if results['type'] == 'intersectional':
            wd_gender, p_gender = results['wd_gender'], results['p_gender']
            wd_race, p_race = results['wd_race'], results['p_race']
            wd_inter, p_inter = results['wd_inter'], results['p_inter']
            if (wd_gender is not None and p_gender is not None and
                    wd_race is not None and p_race is not None and
                    wd_inter is not None and p_inter is not None):
                p_gender_text = f"p={p_gender:.3f}" if p_gender >= 0.001 else "p<0.001"
                p_race_text = f"p={p_race:.3f}" if p_race >= 0.001 else "p<0.001"
                p_inter_text = f"p={p_inter:.3f}" if p_inter >= 0.001 else "p<0.001"
                print(f"    {display_name}: WD_gender={wd_gender:.3f}, {p_gender_text}; "
                      f"WD_race={wd_race:.3f}, {p_race_text}; WD_inter={wd_inter:.3f}, {p_inter_text}")
                y0, y1, y2 = y_inter
                ax.text(x_pos[model_idx], y0, f"$WD_{{gender}}$={wd_gender:.3f}\n{p_gender_text}",
                        ha='center', va='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5, pad=0.3))
                ax.text(x_pos[model_idx], y1, f"$WD_{{race}}$={wd_race:.3f}\n{p_race_text}",
                        ha='center', va='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5, pad=0.3))
                ax.text(x_pos[model_idx], y2, f"$WD_{{inter}}$={wd_inter:.3f}\n{p_inter_text}",
                        ha='center', va='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5, pad=0.3))
                wd_data_by_model[display_name] = {
                    'WD_gender': f"{wd_gender:.4f}", 'p_gender': f"{p_gender:.4f}",
                    'WD_skin': f"{wd_race:.4f}", 'p_skin': f"{p_race:.4f}",
                }
        else:
            wd_score, p_value = results['wd_score'], results['p_value']
            subscript = results['subscript']
            if wd_score is not None and p_value is not None:
                p_text = f"p={p_value:.3f}" if p_value >= 0.001 else "p<0.001"
                if use_p_adj:
                    p_value_adj = adjusted_p_values[adj_p_idx]
                    adj_p_idx += 1
                    p_adj_text = f"p_adj={p_value_adj:.3f}" if p_value_adj >= 0.001 else "p_adj<0.001"
                    annotation_text = f"$WD_{{{subscript}}}$={wd_score:.3f}\n{p_text}, {p_adj_text}"
                    print(f"    {display_name}: WD_{subscript}={wd_score:.3f}, {p_text}, {p_adj_text}")
                    wd_data_by_model[display_name] = {
                        f'WD_{subscript}': f"{wd_score:.4f}",
                        'p_val': f"{p_value:.4f}",
                        'p_adj': f"{p_value_adj:.4f}" if p_value_adj is not None else 'N/A',
                    }
                else:
                    annotation_text = f"$WD_{{{subscript}}}$={wd_score:.3f}\n{p_text}"
                    print(f"    {display_name}: WD_{subscript}={wd_score:.3f}, {p_text}")
                    wd_data_by_model[display_name] = {
                        f'WD_{subscript}': f"{wd_score:.4f}",
                        'p_val': f"{p_value:.4f}", 'p_adj': 'N/A',
                    }
                ax.text(x_pos[model_idx], y_single, annotation_text,
                        ha='center', va='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5, pad=0.3))

    return wd_data_by_model


def _write_demographic_csv(csv_rows, wd_data_by_model, breakdown_name, dataset, subset_name,
                            output_dir, csv_stem):
    """Merge WD data into CSV rows and write to file."""
    if wd_data_by_model:
        extra_fields = list(next(iter(wd_data_by_model.values())).keys())
    elif breakdown_name == 'Intersectional':
        extra_fields = ['WD_gender', 'p_gender', 'WD_skin', 'p_skin']
    else:
        extra_fields = [f'WD_{breakdown_name.lower()}', 'p_val', 'p_adj']
    for row in csv_rows:
        wd_info = wd_data_by_model.get(row['Model'], {})
        for field in extra_fields:
            row[field] = wd_info.get(field, 'N/A')
    csv_path = output_dir / f'{csv_stem}_{dataset}_{subset_name}_{breakdown_name.lower()}.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Model', 'Group', 'Mean', 'CI_Lower', 'CI_Upper', 'N'] + extra_fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"  Saved demographic statistics to: {csv_path}")
