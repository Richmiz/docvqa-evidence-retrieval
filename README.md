# DocVQA evidence retrieval

This repository contains the reproducibility package for *Text, Visual, and Hybrid Evidence Retrieval for Document Visual Question Answering: A Controlled Failure Analysis*. It supports the controlled comparison of BM25, BGE-M3, MiniLM, ColQwen, development-selected reciprocal-rank fusion (RRF), and Qwen2.5-VL answer generation.

The release is intentionally compact. It contains executable code, locked configurations, tests, aggregate results, exact split and sample membership, model snapshot identifiers, and audit summaries. Dataset images, questions, answers, OCR transcriptions, raw predictions, model weights, indexes, annotator identities, and machine-specific logs are not included.

## Evaluation design

The DocVQA experiment uses 5,000 validation questions and a deduplicated corpus of 1,207 pages. A document-disjoint split assigns 1,003 questions from 241 document groups to development and 3,997 questions from 966 groups to testing, with no group overlap. RRF is selected on development data and then applied unchanged to the test set.

Answer generation uses one simple random sample of 1,000 test questions under four evidence conditions: BM25, ColQwen, RRF, and the gold page. A separate 160-question sample, balanced across four retrieval-outcome buckets, is used only for conditional diagnostics. External retrieval evaluation uses 5,187 MP-DocVQA validation questions over 6,510 pages, restricts candidates to pages in the question's document, and applies the DocVQA-selected RRF rule without additional tuning.

## Headline results

| Dataset | System | Recall@1 | Recall@5 |
|---|---|---:|---:|
| DocVQA test | BM25 | 0.3350 | 0.4691 |
| DocVQA test | BGE-M3 | 0.2737 | 0.4071 |
| DocVQA test | ColQwen | 0.5592 | 0.7378 |
| DocVQA test | Locked RRF | 0.5347 | 0.7346 |
| MP-DocVQA | BM25 | 0.7179 | 0.9265 |
| MP-DocVQA | BGE-M3 | 0.7054 | 0.9381 |
| MP-DocVQA | ColQwen | 0.8496 | 0.9740 |
| MP-DocVQA | Locked RRF | 0.8442 | 0.9728 |

On the paired 1,000-question answer sample, Qwen2.5-VL obtained ANLS values of 0.1265, 0.2133, 0.2106, and 0.3952 with BM25, ColQwen, RRF, and gold-page evidence, respectively. Complete point estimates, paired intervals, overlap counts, diagnostic tables, and error decompositions are in [`results/`](results/).

These results support a bounded claim: visual retrieval was stronger than the tested OCR-text retrievers in these two settings, while the fixed RRF rule did not outperform ColQwen and the answer generator remained a substantial bottleneck.

## Repository contents

- `configs/`: development, test, and external evaluation settings with exact model commits.
- `src/beyond_ocr_accuracy/`: dataset preparation, OCR, retrieval, fusion, generation, and analysis code.
- `tests/`: offline unit tests; models and datasets are mocked where needed.
- `results/`: aggregate, publication-facing CSV files only.
- `provenance/`: protocol metadata and identifier-only split, generation, and audit membership.
- `scripts/validate_release.py`: structural, privacy, row-count, metric, and checksum validation.

## Installation

Python 3.11 is required. Linux or WSL with an NVIDIA CUDA environment is recommended for ColQwen and Qwen2.5-VL. Install a GPU-compatible PyTorch build for the host first if the default wheel is unsuitable.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[ocr,quant,dev]"
```

Tesseract 5.3.4 was used for the external OCR run and must be installed separately as a system executable. The dependency pins in `pyproject.toml` record the direct packages in the completed environment; CUDA drivers and the Tesseract binary remain platform-specific.

## Data access

Obtain the source datasets from their providers:

- [DocVQA on Hugging Face](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA)
- [MP-DocVQA on Hugging Face](https://huggingface.co/datasets/lmms-lab-encoder/MP-DocVQA)

The configurations retain the loader identifiers used in the experiment and record the resolved MP-DocVQA commit. Hugging Face may require authentication or acceptance of dataset-specific terms. Generated material is written beneath `data/` and `outputs/`, both of which are excluded from version control.

## DocVQA workflow

Run commands from the repository root.

```bash
# Materialize the 5,000 source records and fill missing OCR text.
boa-build-dataset --config configs/docvqa_test.yaml
boa-run-ocr   --input data/processed/docvqa_5k_examples.jsonl   --output data/processed/docvqa_5k_ocr.jsonl   --engine provided_or_easyocr

# Recreate the document-disjoint development/test split.
boa-build-document-split --config configs/docvqa_test.yaml

# Select RRF using development data only.
boa-bm25 --config configs/docvqa_development.yaml
boa-visual-retrieval --config configs/docvqa_development.yaml
boa-fusion-search --config configs/docvqa_development.yaml

# Run all test retrievers and apply the locked RRF rule.
boa-bm25 --config configs/docvqa_test.yaml
boa-dense-text --config configs/docvqa_test.yaml
boa-minilm --config configs/docvqa_test.yaml
boa-visual-retrieval --config configs/docvqa_test.yaml
boa-locked-fusion --config configs/docvqa_test.yaml

# Build paired generation samples, pass the feasibility gate, and run generation.
boa-build-generation-manifests --config configs/docvqa_test.yaml
boa-run-generation --config configs/docvqa_test.yaml --mode feasibility --pilot-queries 25
boa-run-generation --config configs/docvqa_test.yaml --mode main
boa-run-generation --config configs/docvqa_test.yaml --mode diagnostic
boa-answer-analysis --config configs/docvqa_test.yaml
```

The generation runner is restart-safe. Its recorded setup uses the pinned Qwen2.5-VL-3B-Instruct commit, deterministic decoding, 48 maximum new tokens, and bitsandbytes 4-bit NF4 with bfloat16 computation and double quantization.

## MP-DocVQA workflow

```bash
boa-external-validation preflight --config configs/mpdocvqa.yaml
boa-external-validation prepare --config configs/mpdocvqa.yaml
boa-external-validation ocr --config configs/mpdocvqa.yaml
boa-external-validation bm25 --config configs/mpdocvqa.yaml
boa-external-validation bge-m3 --config configs/mpdocvqa.yaml
boa-external-validation colqwen --config configs/mpdocvqa.yaml
boa-external-validation rrf --config configs/mpdocvqa.yaml
```

The external protocol is page localization within each document, not unrestricted corpus retrieval.

## Verification

```bash
python scripts/validate_release.py
python -m pytest
python -m ruff check .
```

`checksums.sha256` covers every released file except itself. Runtime measurements in the result tables are descriptive wall-clock values from the recorded hardware and are not hardware-independent benchmarks.

## Interpretation limits

The 200-case answer audit is balanced by evidence source and must not be interpreted as the population distribution of all errors. Its primary and second-human verification and subsequent adjudication were computer-assisted. The 300-page OCR analysis also used locked machine drafts in its verification workflow; it is an assisted diagnostic audit, not an independent OCR benchmark, and it does not support an unbiased Tesseract error estimate. These limits are recorded in `provenance/annotation_audits.json`.

## Citation and license

Citation metadata are provided in `CITATION.cff`. No open-source license is assigned to this release; copyright remains with the authors.
