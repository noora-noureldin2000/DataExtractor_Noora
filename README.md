# DataExtractor_Noora

**Automated clinical data extraction from scientific PDFs for systematic reviews and meta-analyses.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

DataExtractor_Noora converts unstructured scientific PDFs into structured extraction data using AI vision models. It ingests study PDFs, performs OCR, parses complex tables, reads figures and graphs via vision-capable LLMs, and applies strict biostatistical rules for clinical variable extraction.

---

## Features

- **PDF Ingestion** — High-fidelity Markdown conversion via Docling with OCR, table structure extraction, and embedded figure/image export
- **Thorough End-to-End Extraction** — Documents are chunked (heading-aware, with overlap) and every chunk is processed to the end; per-chunk results are merged and deduplicated — no more silent truncation of long PDFs
- **Page Map & Scanned-Page OCR** — Fast pdf-inspector pre-flight (PyMuPDF fallback) classifies every page; scanned pages are rendered at 300 DPI and OCRed with Tesseract so text embedded in scanned sections is captured
- **Dedicated Figure OCR** — Tesseract runs directly on exported figures (multi-config, preprocessed) to catch axis labels, tick values, and in-figure table cells; OCR text grounds the vision model for digit-level precision
- **Multi-Model Vision Router** — Swap between local (Ollama/qwen2.5-vl) or cloud (Claude, Gemini, Muse Spark via OpenAI-compatible endpoint) VLMs without code changes
- **Biostatistical Calculation Engine** — Automates Cochrane-style extraction rules (change scores, SD imputation, median/IQR and median/range conversion, SE/CI/p/t back-conversion, baseline discrepancies) with selectable validated estimators (Luo, Wan, Cochrane, Hozo)
- **Unit & Cross-Study Harmonization** — UCUM-style dimensional conversion plus an analyte molecular-weight/valence registry (mg/dL ↔ mmol/L ↔ mEq/L, catalytic activity, cell counts, pressure, temperature), and a merge step that pools MD/SMD or OR/RR/RD with inverse-variance weighting and I²
- **Effect-Size Recovery** — Recovers Cohen's d / Hedges' g from t-tests, one-way and multi-group ANOVA F, ANCOVA, two-way ANOVA, χ², OLS/logistic regression coefficients, ordinal distributions, pretest–posttest and clustered designs
- **Graph & Figure Extraction** — Each figure is processed individually with its OCR text for verification
- **Template Export** — Maps extracted variables to your existing `.xlsx` or `.csv` extraction sheets via LLM or heuristic matching, with "Not Found" flags
- **Audit Trail** — Every imputation and calculation is logged with warnings; mixed data types trigger sensitivity analysis flags
- **NCT Detection** — Automatic ClinicalTrials.gov identifier extraction from document text

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy and configure environment
cp .env.example .env
# Edit .env: set VISION_MODE=local (default) or cloud and add API keys if needed

# 3. Run extraction on a PDF
python main.py study.pdf -v "age" "blood_pressure" "NCT number"

# 4. Run with template export
python main.py study.pdf -v "SBP" "Death" -t template.xlsx --template-output results.xlsx

# 5. Run the statistics-core regression tests (no extra dependencies)
python tests/test_statistics_core.py
```

---

## Installation

### Prerequisites

| Component | Required | Notes |
|-----------|----------|-------|
| Python 3.11+ | Yes | Tested on 3.14 |
| Tesseract OCR 5.x | Yes | Local binary shared by **all** OCR paths (see OCR wiring below). [Install guide](https://github.com/tesseract-ocr/tesseract) |
| Ollama | Local mode only | For `qwen2.5-vl:3b`. [Install guide](https://ollama.ai) |
| API keys | Cloud mode only | Anthropic, Google AI, and/or OpenCode Go (for Muse Spark) |

### OCR Wiring

Docling ships its own default OCR engine, but this repo explicitly wires `TesseractOcrOptions` (`ingestion/converter.py`) so every OCR path uses your local Tesseract install through the single `TESSERACT_CMD` setting:

- **Docling PDF conversion** — `TesseractOcrOptions(tesseract_cmd=...)` for scanned pages and table structure
- **Figure OCR** — `pytesseract` on exported figures (`ingestion/figure_ocr.py`)
- **Scanned-page OCR** — `pytesseract` on 300 DPI page renders (`ingestion/page_mapper.py`)

Ingestion verifies the whole stack at startup (`ingestion/ocr_setup.py`) and logs the Tesseract version it finds.

### Setup

```bash
git clone https://github.com/yourusername/DataExtractor_Noora.git
cd DataExtractor_Noora
pip install -r requirements.txt

# Pull the local vision model (if using local mode)
ollama pull qwen2.5vl:3b

# Configure
cp .env.example .env

# Verify OCR prerequisites (Tesseract binary + Python bindings)
tesseract --version
python -c "import pytesseract; print('pytesseract ok')"
```

---

## Usage

### Basic Extraction

```bash
python main.py clinical_trial.pdf -v "systolic_blood_pressure" "heart_rate" "NCT"
```

### Population & Arm Filtering

```bash
# Extract only adult patients from the intervention arm
python main.py study.pdf -v "BMI" "glucose" --population "adults" --arm "intervention"
```

### Template-Based Export

Prepare an extraction template (`.xlsx`) with your column headers, then:

```bash
python main.py study.pdf -v "SBP" "DBP" -t extraction_template.xlsx
```

The tool will semantically map extracted variables to your columns and populate a new row.

### Cloud Models (better accuracy, requires API keys)

```bash
# Edit .env:
# VISION_MODE=cloud
# CLOUD_PROVIDER=anthropic
# ANTHROPIC_API_KEY=sk-...

python main.py study.pdf -v "age" "outcome" --mode cloud
```

### Muse Spark via OpenCode Go (recommended for figure reading)

Muse Spark 1.3 (the model integrated in the official opencode agent) is accessed through your OpenCode Go subscription — no separate Muse key needed:

```bash
# 1. Sign in to OpenCode Zen, subscribe to Go, copy your API key
#    (same key you paste into the opencode agent via /connect -> OpenCode Go)
# 2. Edit .env:
# VISION_MODE=cloud
# CLOUD_PROVIDER=muse
# OPENCODE_API_KEY=sk-...

python main.py study.pdf -v "age" "outcome" --mode cloud
```

### Cross-Study Merge & Unit Harmonization

Extraction is per study; harmonization is a separate, deterministic step. Point
it at a folder of `*_extraction.json` files (or explicit files) and give a
canonical unit for any outcome that should be converted:

```bash
# Mean difference, converting every glucose result to mg/dL
python main.py --merge-results ./output/results \
  --target-unit glucose=mg/dL \
  --estimator luo \
  --merge-mode md

# Standardized mean difference for incompatible instruments/scales
python main.py --merge-results ./output/results --merge-mode smd

# Automatic: MD when units can be unified, SMD otherwise
python main.py --merge-results ./output/results --merge-mode auto

# Binary outcomes (OR, RR or RD) with pooled estimate + I²
python main.py --merge-results ./output/results --binary-measure or
```

Outputs `merged_harmonized.csv` (one row per arm/outcome), `merged_effects.csv`
(per-study and pooled effects) and `merged_merged.json` in `./output/results`.
Use `--reference-arm control` to pin the comparator, and
`--multi-arm combine` (default) to keep a shared control group from being
counted twice.

### Skip Ingestion (re-use previous conversion)

```bash
python main.py study.pdf -v "HbA1c" --skip-ingestion
```

---

## Biostatistical Rules

The extraction engine enforces the following rules defined in `extraction/biostatistics.py`:

| Rule | Behavior |
|------|----------|
| **Dichotomous data** | Extracts Event/Total only. Percentages are rejected by the prompt. |
| **Mean change** | Calculated as Post - Baseline if not explicitly reported. |
| **SD change imputation** | `sqrt(SD_baseline + SD_final - 2 * Corr * SD_baseline * SD_final)` with Corr defaulting to 0.5 |
| **Baseline = 0** | Uses post-intervention mean when baseline is effectively zero. |
| **Mixed data types** | Flags when "Change" and "Post" data are mixed; recommends sensitivity analysis. |
| **Unequal baselines** | Warns if arm baselines differ by >50%, as post-intervention data may be misleading. |
| **Median/IQR** | Selectable: `luo` (default, sample-size weighted mean), `wan`, `cochrane` (mean ≈ median, SD = IQR/1.35), or `legacy`. |
| **Median/range** | Selectable: `hozo`, `wan`, `luo` (default), or `walter_yao` (Wan approximation, flagged). |
| **SE → SD** | `SD = SE × √n` |
| **CI → SD** | `SE = (U − L) / (2z)` (t-distribution when n < 60), then `SD = SE × √n` |
| **p/t → SD** | Invert the p-value to a t statistic with the reported df, `SE = effect/t`, then `SD = SE × √n` |
| **Mean/SD → median/IQR** | Approximate reverse direction under normality (`IQR ≈ 1.35 × SD`), always flagged. |
| **t / F / χ² → SMD** | Recovers Cohen's d from t-tests, one-way ANOVA (df = 1 or MS_between/F), ANCOVA and two-way ANOVA error terms, and 2×2 χ² |
| **Regression → SMD** | OLS treatment-dummy B with full-sample SD; logistic B via logit (`B√3/π`), Cox (`B/1.65`) or probit |
| **Ordinal data** | Converts ordered level frequencies to group mean/SD (scores 0..k assumed equally spaced) |
| **Correlations** | Point-biserial/phi → d (equal or unequal n), Fisher's z pooling, continuous-exposure r → SMD |
| **Design adjustments** | Morris pretest–posttest d, WWC cluster adjustment with configurable ICC, change-SD correlation back-calculation |
| **Missing dispersion** | Flags any mean/median row without SD/SE/CI/IQR/range; it cannot be pooled. |
| **Adjusted vs crude** | The prompt prefers confounder-adjusted estimates and the merge step warns on mixed/adjusted-crude data. |

### Unit conversion (`extraction/units.py`)

Two layers with separate handling for dispersion:

1. **Dimensional (UCUM-style).** Messy strings are normalised (`10^3/uL` →
   `10*3/uL`, `K/mcL` → `10*3/ul`, `mEq/L` → `meq/L`, `%`/`V/V`/`RATIO`
   handling) and resolved algebraically. Covered: mass concentrations
   (mg/dL, mg/L, g/L, g/dL, µg/dL, ng/mL, pg/mL), substance concentrations
   (mol/L, mmol/L, µmol/L, nmol/L, pmol/L), equivalents (Eq/L, mEq/L, µEq/L),
   catalytic activity (U/L ↔ µkat/L), cell counts (`/µL`, `10^3/µL`,
   `10^9/L`, `K/mcL`), pressure (mmHg ↔ kPa ↔ mbar), temperature (°C ↔ °F ↔ K),
   time, length, mass, and dimensionless fractions.
2. **Molar / equivalence.** mg/dL ↔ mmol/L ↔ mEq/L through an analyte registry
   (`ANALYTES`) with molecular weight, ionic valence and LOINC code. Covered
   analytes include glucose, cholesterol fractions, triglycerides, creatinine,
   bilirubin, urea/BUN, uric acid, lactate, calcium, magnesium, phosphorus,
   sodium, potassium, chloride, bicarbonate, iron, cortisol, free T4,
   vitamin B12, and HbA1c.

HbA1c supports NGSP (%) ↔ IFCC (mmol/mol) and HbA1c → estimated average
glucose (ADAG equation, flagged as an estimate).

If the optional `ucumvert` + `pint` stack is installed, it is used as a
fallback for units the built-in registry does not know; otherwise the registry
covers the clinical units above with no extra dependency.

Converting a mean or quartile applies the full affine transform; converting an
SD/SE/IQR applies `abs(scale)` only, so offsets never corrupt dispersion.
Variances (MS_error, MS_between) are scaled by `scale²`. Every analyte or
assumption-based conversion appends a warning to the record.

### Cross-study merge (`extraction/harmonize.py`)

- Normalizes every continuous record to mean ± SD, then to a canonical unit
- Computes within-study MD or Hedges' g (SMD) using a detected/preferred control arm
- Computes unadjusted OR/RR/RD from 2×2 counts with 0.5 continuity correction
- Pools effects with inverse-variance weighting and reports Q, df and I²
- Recovers SMDs from reported t/F/χ²/regression statistics when raw group means are absent
- Combines multiple comparison arms that share one control (`--multi-arm`)

---

## Project Structure

```
DataExtractor_Noora/
├── config.py                    # Environment-based configuration
├── main.py                      # CLI entry point
├── ingestion/
│   ├── converter.py             # Docling PDF to Markdown + images
│   ├── page_mapper.py           # Per-page text map (pdf-inspector/PyMuPDF) + scanned-page OCR
│   └── figure_ocr.py            # Dedicated Tesseract OCR on exported figures
├── models/
│   ├── router.py                # Vision model routing (local/cloud)
│   ├── local.py                 # Ollama VLM connector
│   ├── cloud.py                 # Claude, Gemini & Muse connectors
│   └── exceptions.py            # Custom error types
├── extraction/
│   ├── engine.py                # Chunked map-reduce extraction orchestration
│   ├── chunker.py               # Heading-aware overlapping chunking
│   ├── biostatistics.py         # Estimators, effect sizes, pooling
│   ├── units.py                 # Deterministic physical/biochemical unit conversion
│   ├── harmonize.py             # Cross-study normalization, merge and export
│   └── prompts.py               # LLM prompt templates
├── export/
│   └── template_exporter.py     # Template mapping and Excel/CSV export
├── tests/
│   └── test_statistics_core.py  # Dependency-free regression tests
└── utils/
    └── helpers.py               # JSON I/O, logging
```

---

## Configuration

All configuration is via `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_MODE` | `local` | `local` or `cloud` |
| `OLLAMA_MODEL` | `qwen2.5vl:3b` | Local vision model name |
| `CLOUD_PROVIDER` | `anthropic` | `anthropic`, `gemini`, or `muse` |
| `CLAUDE_MODEL` | `claude-3-5-sonnet-20241022` | Claude model ID |
| `GEMINI_MODEL` | `gemini-2.5-pro-exp-03-25` | Gemini model ID |
| `OPENCODE_API_KEY` | (empty) | OpenCode Go subscription key from the Zen console (same key used in the opencode agent) |
| `OPENCODE_API_BASE` | `https://opencode.ai/zen/go/v1` | OpenCode Go API base URL (Muse uses its `/responses` endpoint) |
| `OPENCODE_MODEL` | `muse-spark-1.3-contributor` | Muse Spark model ID (verify IDs at `https://opencode.ai/zen/go/v1/models`) |
| `DEFAULT_CORR` | `0.5` | Default correlation coefficient for SD imputation |
| `MEDIAN_IQR_METHOD` | `luo` | Missing-SD estimator: `legacy`, `cochrane`, `wan`, `luo` |
| `MEDIAN_RANGE_METHOD` | `luo` | Median/range estimator: `hozo`, `wan`, `luo`, `walter_yao` |
| `DEFAULT_CI_LEVEL` | `0.95` | Confidence level assumed when a study reports only a CI |
| `DEFAULT_ICC` | `0.20` | Default intra-class correlation for clustered-design adjustments |
| `TESSERACT_CMD` | `tesseract` | Tesseract OCR executable path |

---

## Output

After running, results are written to `./output/`:

```
output/
├── markdown/{study_name}/       # High-fidelity Markdown conversion
│   └── {study_name}_pagemap.json    # Per-page text map + OCR-needs diagnostics
├── extracted_images/{study_name}/  # Figures and graphs from PDF
│   ├── fig_0001.ocr.txt            # Per-figure OCR text (audit trail)
│   └── {study_name}_figure_ocr.json  # Figure OCR text map
└── results/
    ├── {study_name}_extraction.json   # Structured extraction data
    ├── {study_name}_graphs.json       # Per-figure graph data (with OCR grounding)
    ├── {study_name}_template_output.xlsx  # Template-populated export (if requested)
    ├── merged_harmonized.csv          # One row per arm/outcome (merge step)
    ├── merged_effects.csv             # Per-study + pooled effects
    └── merged_merged.json             # Full harmonization audit trail
```

---

## License

MIT

---

## Acknowledgments

This project draws inspiration from:
- [google/langextract](https://github.com/google/langextract) — Grounded extraction traceability
- [opendatalab/mineru](https://github.com/opendatalab/mineru) — Document parsing
- [JackKuo666/sci-data-extractor](https://github.com/JackKuo666/sci-data-extractor) — Scientific extraction prompt design
- [docling-project/docling](https://github.com/docling-project/docling) — PDF document conversion
- [amElnagdy/guard-skills](https://github.com/amElnagdy/guard-skills) — Code quality gate patterns
