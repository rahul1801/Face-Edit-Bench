# Face-Edit Benchmarking

![Teaser](artifacts/face_edit_bench.drawio.png)

We released a benchmark for evaluating text-guided editing models across identity preservation, semantic consistency, and overediting — broken down by demographic subgroups. This work is part of our ACMMM 2026 Oral paper: https://arxiv.org/pdf/2608.28802.

---

## Metrics

| Script | Metrics |
|--------|---------|
| `fss_and_sc_analysis.py` | **FSS** (Face Similarity Score) — identity preservation across edit steps; **SC** (Semantic Consistency) — edit instruction fidelity; **Drop_FSS** — relative FSS drop from base to edits |
| `oer_analysis.py` | **OER** (Overediting Rate) — rate of unintended attribute changes triggered by an edit |
| `compare_human_vlm_annotations.py` | Agreement between human annotations and VLM predictions on facial attribute distributions |

---

## Setup

```bash
git clone https://github.com/rahul1801/Face-Edit-Bench.git
cd Face-Edit-Bench
pip install numpy scipy matplotlib pandas
```

---

## Data

All data is hosted on HuggingFace: [rnair21/Face-Edit-Bench](https://huggingface.co/datasets/rnair21/Face-Edit-Bench/tree/main)

Download the following files:

| File | Used by |
|------|---------|
| `face_edit_results_metadata.tar.gz` | `fss_and_sc_analysis.py`, `oer_analysis.py` |
| `face_edit_attributes.json` | `oer_analysis.py` |
| `list_attr_celeba.txt` | `fss_and_sc_analysis.py`, `oer_analysis.py` (demographic analysis only) |
| `celebset_unique_images.csv` | `fss_and_sc_analysis.py`, `oer_analysis.py` (demographic analysis only) |

```bash
# Install HuggingFace CLI if needed
pip install huggingface_hub

# Download all files
huggingface-cli download rnair21/Face-Edit-Bench \
    --repo-type dataset \
    --local-dir ./face_edit_bench_data
```

Extract the results archive:

```bash
tar -xzf face_edit_bench_data/face_edit_results_metadata.tar.gz -C face_edit_bench_data/
```

After extraction, your data directory should look like:

```
face_edit_bench_data/
├── face_edit_results_metadata/   ← extracted results
├── face_edit_attributes.json
├── list_attr_celeba.txt
└── celebset_unique_images.csv
```

---

## Running the Analysis

### FSS, SC, and Drop_FSS

```bash
python fss_and_sc_analysis.py \
    --face_edit_metadata face_edit_bench_data/face_edit_results_metadata \
    --celeba_annotations face_edit_bench_data/list_attr_celeba.txt \
    --celebset_annotations face_edit_bench_data/celebset_unique_images.csv
```

To run demographic bias analysis:

```bash
python fss_and_sc_analysis.py \
    --face_edit_metadata face_edit_bench_data/face_edit_results_metadata \
    --celeba_annotations face_edit_bench_data/list_attr_celeba.txt \
    --celebset_annotations face_edit_bench_data/celebset_unique_images.csv \
    --demographic_bias_analysis true
```

With Benjamini-Hochberg correction:

```bash
python fss_and_sc_analysis.py \
    --face_edit_metadata face_edit_bench_data/face_edit_results_metadata \
    --celeba_annotations face_edit_bench_data/list_attr_celeba.txt \
    --celebset_annotations face_edit_bench_data/celebset_unique_images.csv \
    --demographic_bias_analysis true \
    --bh_correction true
```

Outputs are saved to `analysis_output_fss_and_sc/` inside the cloned repo directory.

---

### OER (Overediting Rate)

```bash
python oer_analysis.py \
    --face_edit_metadata face_edit_bench_data/face_edit_results_metadata \
    --face_edit_attributes face_edit_bench_data/face_edit_attributes.json \
    --celeba_annotations face_edit_bench_data/list_attr_celeba.txt \
    --celebset_annotations face_edit_bench_data/celebset_unique_images.csv
```

With demographic analysis and BH correction:

```bash
python oer_analysis.py \
    --face_edit_metadata face_edit_bench_data/face_edit_results_metadata \
    --face_edit_attributes face_edit_bench_data/face_edit_attributes.json \
    --celeba_annotations face_edit_bench_data/list_attr_celeba.txt \
    --celebset_annotations face_edit_bench_data/celebset_unique_images.csv \
    --demographic_bias_analysis true \
    --bh_correction true
```

Outputs are saved to `analysis_output_oer/` inside the cloned repo directory.

---

### Human vs VLM Annotation Agreement

Edit the paths at the top of `compare_human_vlm_annotations.py`:

```python
HUMAN_ANN_DIR  = Path("/path/to/human_ann_state_dict")
COMPUTED_DIR   = Path("/path/to/computed_state_dicts")
```

Then run:

```bash
python compare_human_vlm_annotations.py
```

Confusion matrix figures are saved to `confusion_matrices/`.

---

## License

CC-BY-4.0
