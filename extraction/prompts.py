CLINICAL_EXTRACTION_PROMPT = """You are a clinical data extraction specialist. Extract the following variables from the provided study document/images. Return your answer as structured JSON.

Extraction Guidelines:
1. DICHOTOMOUS OUTCOMES: Extract Event and Total numbers only. Do NOT extract percentages.
2. CONTINUOUS OUTCOMES: Extract Mean and SD. Note whether data is reported as change-from-baseline or post-intervention. Also extract the UNIT exactly as reported (e.g. "mg/dL", "mmol/L", "weeks").
3. BASELINE DATA: Extract baseline Mean and SD when available.
4. DISPERSION: Extract whichever measure of spread is reported - SD, SE (SEM), 95% CI (lower/upper), IQR (Q1/Q3), or range (min/max). Do NOT leave a row with only a mean/median and no dispersion; if no spread is reported, still return the row and set all spread fields to null so it can be flagged.
5. MEDIAN/IQR: If only Median and IQR are reported, extract median, Q1, Q3 and sample size.
6. MEDIAN/RANGE: If only Median and Range are reported, extract median, min and max and sample size.
7. P-VALUES / T-STATISTICS: If a p-value or t-statistic is reported with an effect estimate, extract it; it can be back-converted to an SD.
8. NCT NUMBERS: Look for ClinicalTrials.gov identifiers (NCTxxxxxxxx).
9. ARM/POPULATION: Identify all intervention arms by the levels of the independent variable (e.g. treatment vs control, exposure tertiles). Do NOT treat model subgroups such as age or sex strata as separate arms.
10. ADJUSTED VS CRUDE: Prefer confounder-adjusted effect estimates (often in narrative text) over unadjusted/crude values (often raw tables or 2x2 counts). Note which one you used.
11. INDEPENDENCE: If several outcome measures or several experimental arms share one control group, extract each separately and note the shared control so the merge step can avoid double-counting.
12. NON-STANDARD STATISTICS: When group means/SDs are not reported, extract the test statistic and its degrees of freedom (t, F with df1/df2, chi-square), the ANOVA mean squares (MS_between, MS_error, df_error), the full-sample SD, or the regression coefficient and its SE. Also extract ordinal level frequencies when only an ordinal distribution is shown. These allow the harmonizer to recover a standardized effect.
13. REPEATED FOLLOW-UP: Record the time point for every outcome (e.g. "6 months", "1 year"). Do not merge different follow-up times into one row.
14. CHUNKED DOCUMENT: The text below is ONE CHUNK of a longer document (all chunks are processed in order, so the full study is covered). The chunk may start or end mid-section. Extract ONLY values explicitly present in this chunk's text. Never invent or estimate values. If nothing matches in this chunk, return an empty arms list.

User-defined extraction variables:
{variables_json}

Document chunk {chunk_context}:
{document_text}

Respond with JSON only in this format:
{{
  "nct_number": "NCTxxxxxxx or null",
  "arms": [
    {{
      "label": "Arm name",
      "population": "Specific population if applicable",
      "continuous": [
        {{
          "variable": "variable name",
          "n": number or null,
          "unit": "unit as reported or null",
          "mean": number or null,
          "sd": number or null,
          "se": number or null,
          "ci_lower": number or null,
          "ci_upper": number or null,
          "ci_level": 0.95,
          "median": number or null,
          "q1": number or null,
          "q3": number or null,
          "iqr": number or null,
          "min": number or null,
          "max": number or null,
          "p_value": number or null,
          "t_statistic": number or null,
          "n2": number or null,
          "f_statistic": number or null,
          "df1": number or null,
          "df2": number or null,
          "ms_between": number or null,
          "ms_error": number or null,
          "df_error": number or null,
          "chi2": number or null,
          "covariate_r": number or null,
          "full_sample_sd": number or null,
          "regression_b": number or null,
          "regression_se": number or null,
          "icc": number or null,
          "clusters": number or null,
          "ordinal_counts": [frequency per ordered level] or null,
          "design": "pretest_posttest" or "cluster" or "logistic" or "ols" or null,
          "baseline_mean": number or null,
          "baseline_sd": number or null,
          "post_mean": number or null,
          "post_sd": number or null,
          "mean_change": number or null,
          "sd_change": number or null,
          "data_type": "post" or "change" or "median_iqr" or "median_range",
          "timepoint": "e.g. 6 months, 1 year, or null",
          "adjusted": true or false,
          "source_page": page number or null
        }}
      ],
      "dichotomous": [
        {{
          "variable": "variable name",
          "events": number,
          "total": number,
          "source_page": page number or null
        }}
      ]
    }}
  ]
}}
"""


GRAPH_EXTRACTION_PROMPT = """You are a clinical data extractor specializing in reading forest plots, bar charts, and line graphs. Analyze the provided figure image and extract numerical data values visible on the plot.

For forest plots:
- Extract each study row (author, year, effect size, CI lower, CI upper, weight/events/total if shown)
- Identify the pooled effect estimate diamond

For bar/line charts:
- Extract group labels and corresponding values
- Note error bars (SD, SE, or CI) if present

Extract all visible numerical values precisely as they appear on the figure.

Tesseract OCR was run on this figure and captured embedded text (axis labels, tick values, data labels, in-figure table cells). Use this OCR text to VERIFY your reading of exact digits and labels. When your visual reading conflicts with the OCR text, prefer the value supported by the OCR text unless it is clearly a segmentation artifact.

OCR text from this figure:
{ocr_text}

User-defined extraction variables:
{variables_json}

Respond with JSON containing the extracted data points.
"""


TEMPLATE_MAPPING_PROMPT = """You are a data mapping specialist for systematic review extraction. Given a list of extracted variable names and a list of template column headers, semantically map each variable to the most appropriate column.

Rules:
- Match by meaning, not exact string. "Age" may map to "Participant_Mean_Age_Years".
- A single variable may map to multiple columns if the template separates values (e.g. "SBP_Intervention_Mean", "SBP_Control_Mean").
- If no meaningful match exists for a variable, return an empty string.
- Return ONLY a JSON object with variable names as keys and matched column names (or empty string) as values.

Variable names: {variable_names}
Template headers: {template_headers}

Respond with JSON only:
{{
  "variable_name_1": "Matched Column Name or ''",
  "variable_name_2": "Matched Column Name or ''"
}}
"""
