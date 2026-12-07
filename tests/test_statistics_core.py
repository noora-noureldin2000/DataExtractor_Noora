"""Dependency-free regression tests for the statistics core.

Run with::

    python tests/test_statistics_core.py
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from extraction import biostatistics as bs
from extraction import units
from extraction.biostatistics import ContinuousData
from extraction.harmonize import (
    export_merged,
    merge_studies,
    parse_target_units,
)

PASSED = 0


def check(label: str, condition: bool) -> None:
    global PASSED
    if not condition:
        raise AssertionError(f"FAILED: {label}")
    PASSED += 1


def close(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


# --- units -----------------------------------------------------------------
check("glucose mmol/L -> mg/dL", close(units.convert_value(5.5, "mmol/L", "mg/dL", "glucose"), 99.1001, 0.01))
check("cholesterol factor", close(units.convert_value(5.0, "mmol/L", "mg/dL", "total_cholesterol"), 193.35, 0.01))
check("triglycerides factor", close(units.convert_value(1.7, "mmol/L", "mg/dL", "triglycerides"), 150.569, 0.01))
check("g/L -> mg/dL", close(units.convert_value(1.0, "g/L", "mg/dL"), 100.0))
check("time hours -> days", close(units.convert_value(36, "hour", "day"), 1.5))
check("dispersion uses abs(scale)", close(units.convert_dispersion(2, "mmol/L", "mg/dL", "glucose"), 36.0364, 0.01))
check("HbA1c % -> mmol/mol", close(units.convert_value(7.0, "%", "mmol/mol"), 53.0057, 0.01))
check("HbA1c -> eAG mg/dL", close(units.convert_value(7.0, "%", "mg/dL"), 154.2, 0.01))
check("HbA1c -> eAG mmol/L", close(units.convert_value(7.0, "%", "mmol/L"), 8.54, 0.01))
check("mEq -> mmol monovalent", close(units.convert_value(140, "mEq/L", "mmol/L", "sodium"), 140.0))
check("mEq -> mmol divalent", close(units.convert_value(5, "mEq/L", "mmol/L", "calcium"), 2.5))
check("mEq -> mg/dL divalent", close(units.convert_value(5, "mEq/L", "mg/dL", "calcium"), 10.02, 0.02))
check("pressure mmHg -> kPa", close(units.convert_value(100, "mm[Hg]", "kPa"), 13.3322, 0.01))
check("temperature C -> F", close(units.convert_value(37, "C", "F"), 98.6, 0.01))
check("temperature F -> C", close(units.convert_value(98.6, "F", "C"), 37.0, 0.01))
check("catalytic U/L -> ukat/L", close(units.convert_value(60, "U/L", "ukat/L"), 1.0))
check("cell count 10^3/uL -> 10^9/L", close(units.convert_value(1, "10^3/uL", "10^9/L"), 1.0))
check("cell count K/mcL -> /uL", close(units.convert_value(1, "K/mcL", "/uL"), 1000.0))
check("UCUM normalisation", "10*3/uL" in units.normalize_ucum("10^3/uL"))
check("analyte longest match", units.infer_analyte("LDL cholesterol") == "ldl_cholesterol")

try:
    units.convert_value(1, "furlong", "mg/dL")
    check("unknown unit raises", False)
except units.UnitConversionError:
    check("unknown unit raises", True)

try:
    units.conversion("mmol/L", "mg/dL")  # no analyte
    check("cross-concentration needs analyte", False)
except units.UnitConversionError:
    check("cross-concentration needs analyte", True)

# --- continuous estimators -------------------------------------------------
mean, sd, _ = bs.estimate_mean_sd_from_median_iqr(15, 10, 20, 100, "luo")
check("luo mean", close(mean, 15.0))
check("luo sd", close(sd, 7.5220, 0.01))
_, sd_c, _ = bs.estimate_mean_sd_from_median_iqr(15, 10, 20, 100, "cochrane")
check("cochrane sd", close(sd_c, 10 / 1.35))
check("legacy wrapper", bs.convert_median_iqr_to_mean_sd(15, 10, 20, 10) == (15.0, 10 / 1.35))
_, sd_small, _ = bs.estimate_mean_sd_from_median_iqr(15, 10, 20, 1, "luo")
check("median/IQR n<2 fallback", close(sd_small, 10 / 1.35))

mean, sd, _ = bs.estimate_mean_sd_from_median_range(0, 20, 10, 100, "luo")
check("range luo mean", close(mean, 10.0))
check("range luo sd", close(sd, 4.0023, 0.01))
mean, sd, _ = bs.estimate_mean_sd_from_median_range(0, 20, 10, 10, "hozo")
check("range hozo mean", close(mean, 10.0))

check("se -> sd", close(bs.se_to_sd(2, 25), 10.0))
check("ci -> sd", close(bs.ci_to_sd(8, 12, 100)[0], 10.2043, 0.01))
check("ci -> sd small n", close(bs.ci_to_sd(8, 12, 20)[0], 4.2734, 0.01))
sd_p, se_p, t_p, _ = bs.p_to_sd(0.05, 2, 30)
check("p -> sd", close(sd_p, 5.3561, 0.01))
check("p -> t", close(t_p, 2.0452, 0.01))
check("t -> sd", close(bs.t_to_sd(2.0, 2, 30)[0], 5.4772, 0.01))

combined = bs.combine_groups([10, 14], [2, 2], [30, 30])
check("combine groups mean", close(combined["mean"], 12.0))
check("combine groups sd", close(combined["sd"], 2.8284, 0.01))

smd = bs.smd(10, 2, 30, 8, 2, 30)
check("smd d", close(smd["d"], 1.0))
check("smd hedges", 0 < smd["g"] < 1.0)
md = bs.mean_difference(10, 2, 30, 8, 2, 30)
check("md estimate", close(md["estimate"], 2.0))

reverse = bs.mean_sd_to_median_iqr(10, 2)
check("reverse median", close(reverse["median"], 10))
check("reverse iqr", close(reverse["iqr"], 2.6979, 0.01))

# --- ContinuousData pipeline ----------------------------------------------
cd = ContinuousData(
    group_label="arm", n=50, variable="glucose",
    median=6.0, q1=5.0, q3=7.0, unit="mmol/L", data_type="median_iqr",
)
cd.convert_median_iqr("luo")
cd.convert_unit("mg/dL", "glucose")
check("record unit converted", cd.unit == "mg/dl")
check("record mean converted", close(cd.mean, 108.11, 0.1))
check("record sd converted", close(cd.sd, 27.51, 0.1))
check("record audit trail", cd.converted_from is not None)

# Affine conversion must not shift an SD by the offset.
hba1c = ContinuousData(group_label="a", n=100, mean=7.0, sd=1.0, unit="%")
hba1c.convert_unit("mg/dL")
check("affine mean", close(hba1c.mean, 154.2, 0.01))
check("affine sd ignores offset", close(hba1c.sd, 28.7, 0.01))

no_dispersion = ContinuousData(group_label="a", n=20, variable="x", mean=5.0)
check("missing dispersion flagged", any("dispersion" in i for i in no_dispersion.validate()))
check("missing n flagged", ContinuousData(group_label="a", n=None, mean=1, sd=1).validate())

# --- binary outcomes -------------------------------------------------------
table = bs.two_by_two(10, 50, 20, 50)
check("OR", close(table["or"].estimate, 0.375))
check("RR", close(table["rr"].estimate, 0.5))
check("RD", close(table["rd"].estimate, -0.2))
check("OR log SE", close(table["or"].log_se, math.sqrt(1 / 10 + 1 / 40 + 1 / 20 + 1 / 30)))

zero = bs.two_by_two(0, 20, 5, 20)
check("zero-cell correction flagged", "continuity correction" in " ".join(zero["or"].warnings).lower())

check("OR -> RR", close(bs.or_to_rr(0.375, 0.4), 0.5))
check("RR -> OR roundtrip", close(bs.rr_to_or(bs.or_to_rr(0.375, 0.4), 0.4), 0.375))
check("HR -> RR (HR>1)", close(bs.hr_to_rr(2.0, 0.1), 1.9))
check("HR -> RR (HR<1)", close(bs.hr_to_rr(0.5, 0.1), 0.5132, 0.001))
check("SMD -> OR", close(bs.smd_to_or(1.0), 6.1337, 0.01))
check("OR -> SMD roundtrip", close(bs.or_to_smd(bs.smd_to_or(0.8)), 0.8))
check("point-biserial", close(bs.point_biserial_to_d(0.5), 1.1547, 0.01))
check("beta scaling", bs.b_to_beta(2, 3, 6) == (1.0, 0.5))
check("HR -> OR", bs.hr_to_or(2.0, 0.1) == bs.rr_to_or(bs.hr_to_rr(2.0, 0.1), 0.1))

sample = bs.describe_sample([10, 12, 14, 16])
check("describe n", sample["n"] == 4)
check("describe mean", close(sample["mean"], 13.0))
check("describe sd", close(sample["sd"], 2.58199, 0.001))
check("describe sem", close(sample["sem"], 1.29099, 0.001))

sd_two, se_two, _, _ = bs.p_to_sd(0.05, 2.0, 30, df=58, n2=30)
check("two-group p -> sd", sd_two > se_two)
check("sd -> sem", close(bs.sd_to_sem(10, 25), 2.0))
check("classify binary-binary",
      bs.classify_effect_family("binary", "binary")["family"] == "binary-binary")
check("classify binary-continuous",
      bs.classify_effect_family("binary", "continuous")["family"] == "binary-continuous")
check("classify continuous-binary",
      bs.classify_effect_family("continuous", "binary")["family"] == "continuous-binary")
check("classify continuous-continuous",
      bs.classify_effect_family("continuous", "continuous")["family"] == "continuous-continuous")

# --- effect-size recovery from non-standard statistics --------------------
check("d from t", close(bs.d_from_t(2.5, 30, 30)["d"], 0.6455, 0.001))
check("d from F", close(bs.d_from_f_two_groups(6.25, 30, 30)["d"], 0.6455, 0.001))
check("d from chi2", close(bs.d_from_chi2(4, 50, 50)["d"], 0.4082, 0.001))
check("ANCOVA pooled SD",
      close(bs.pooled_sd_from_ancova(10, 57, 0.5), 3.6845, 0.01))
check("two-way ANOVA pooled SD",
      close(bs.pooled_sd_from_two_way_anova(10, 56, 1, 1, 4, 2), 3.2695, 0.01))
ols = bs.d_from_ols_b(2, 10, 30, 30, se_b=0.5)
check("OLS d", close(ols["d"], 0.1993, 0.001))
check("OLS se", close(ols["se"], 0.0498, 0.001))
check("logistic B -> d",
      close(bs.logistic_b_to_d(0.693147)["d"], 0.3822, 0.001))
check("r -> d unequal n",
      close(bs.r_to_d_unequal(0.5, 30, 70), 1.2599, 0.001))
check("fisher z roundtrip",
      close(bs.fisher_z_to_r(bs.fisher_z(0.5)), 0.5))
check("fisher z se", close(bs.fisher_z_se(100), 1 / math.sqrt(97)))
pooled_z = bs.pool_fisher_z([0.5, 0.6], [100, 120])
check("pooled fisher z", 0.5 < pooled_z["r"] < 0.6)
ordinal = bs.ordinal_group_stats([5, 10, 5])
check("ordinal mean", close(ordinal["mean"], 1.0))
check("ordinal sd", close(ordinal["sd"], 0.7255, 0.001))
check("pretest/posttest d",
      close(bs.pretest_posttest_d(3, 1, 2, 2, 30, 30)["d"], 1.0))
check("cluster adjustment",
      close(bs.cluster_adjust_d(0.5, 100, 10, 0.2)["lambda"], 0.9596, 0.001))
check("corr from change SDs",
      close(bs.corr_from_change_sds(10, 12, 5)["r"], 0.9125, 0.001))
check("pooled SD from full-sample SD",
      close(bs.pooled_sd_from_full_sample(10, 10, 8, 30, 30), 10.0344, 0.01))
check("geometric mean log SD",
      close(bs.geometric_mean_sd(2.0, 1.5, 2.5, 100)["log_sd"], 1.3032, 0.01))
check("ratio of means",
      close(bs.ratio_of_means(10, 8, 2, 30, 2, 30)["estimate"], 1.25, 0.001))
check("SD change from correlation",
      close(bs.sd_change_from_corr(10, 12, 0.5), 11.1355, 0.001))
check("formula reference", "Cochrane" in bs.formula_reference("sd_from_ci"))

recovered = ContinuousData(
    group_label="drug", n=30, n2=30, t_statistic=2.5, variable="x"
).recover_standardized_effect()
check("ContinuousData recovers t", recovered is not None and recovered["method"] == "t statistic")
check("ContinuousData recovers g", close(recovered["g"], 0.6371, 0.001))
recovered_f = ContinuousData(
    group_label="drug", n=30, n2=30, f_statistic=6.25, df1=1, variable="x"
).recover_standardized_effect()
check("ContinuousData recovers F", recovered_f is not None)
ordinal_record = ContinuousData(
    group_label="drug", n=20, variable="x", ordinal_counts=[5, 10, 5]
)
ordinal_record.normalize_to_mean_sd()
check("ordinal record mean/SD", close(ordinal_record.mean, 1.0) and close(ordinal_record.sd, 0.7255, 0.001))
logistic_record = ContinuousData(
    group_label="drug", n=100, n2=100, regression_b=math.log(2),
    regression_se=0.1, design="logistic", variable="x",
).recover_standardized_effect()
check("ContinuousData recovers logistic B",
      logistic_record is not None and "logit" in str(logistic_record["method"]))
check("logistic recovery has SE", logistic_record.get("se") is not None)

pooled = bs.pool_log_effects([math.log(0.5), math.log(0.6)], [0.2, 0.25])
check("inverse-variance pooling", pooled["se"] > 0)

# --- cross-study harmonization --------------------------------------------
fixture = Path(tempfile.mkdtemp())
study_a = {
    "study_id": "A",
    "arms": [
        {"label": "Intervention", "continuous": [
            {"variable": "glucose", "n": 40, "mean": 110.0, "sd": 12.0,
             "unit": "mg/dL", "data_type": "post"}],
         "dichotomous": [{"variable": "response", "events": 20, "total": 40}]},
        {"label": "Control", "continuous": [
            {"variable": "glucose", "n": 40, "mean": 100.0, "sd": 10.0,
             "unit": "mg/dL", "data_type": "post"}],
         "dichotomous": [{"variable": "response", "events": 10, "total": 40}]},
    ],
}
study_b = {
    "study_id": "B",
    "arms": [
        {"label": "Treatment", "continuous": [
            {"variable": "glucose", "n": 50, "median": 6.0, "q1": 5.0,
             "q3": 7.0, "unit": "mmol/L", "data_type": "median_iqr"}],
         "dichotomous": [{"variable": "response", "events": 25, "total": 50}]},
        {"label": "Placebo", "continuous": [
            {"variable": "glucose", "n": 50, "median": 5.5, "q1": 4.5,
             "q3": 6.5, "unit": "mmol/L", "data_type": "median_iqr"}],
         "dichotomous": [{"variable": "response", "events": 15, "total": 50}]},
    ],
}
(fixture / "A_extraction.json").write_text(json.dumps(study_a), encoding="utf-8")
(fixture / "B_extraction.json").write_text(json.dumps(study_b), encoding="utf-8")

merged = merge_studies(
    [fixture], target_units={"glucose": "mg/dL"}, estimator="luo", mode="md"
)
check("two studies merged", merged["studies"] == 2)
check("one canonical unit", merged["outcomes"]["glucose"]["units"] == ["mg/dl"])
check("four records", len(merged["records"]) == 4)
check("binary outcome discovered", "response" in merged["outcomes"])
pooled = merged["outcomes"]["glucose"]["pooled_continuous"]
check("pooled continuous exists", pooled is not None and pooled["k"] == 2)
check("binary pooled exists", merged["outcomes"]["response"]["pooled_binary"] is not None)

records_csv, effects_csv = export_merged(merged, fixture)
check("records csv written", records_csv.exists())
check("effects csv written", effects_csv.exists())

smd_merged = merge_studies([fixture], mode="smd")
check("smd effects produced",
      any(e.get("effect_type") == "SMD"
          for e in smd_merged["outcomes"]["glucose"]["continuous_effects"]))

# Auto mode falls back to SMD when units cannot be converted.
scale_fixture = fixture / "scales"
scale_fixture.mkdir()
for study_id, unit in (("ScalesA", "HAM-D"), ("ScalesB", "BDI")):
    study = {
        "study_id": study_id,
        "arms": [
            {"label": "Drug", "continuous": [
                {"variable": "depression", "n": 30, "mean": 18.0,
                 "sd": 4.0, "unit": unit}]},
            {"label": "Control", "continuous": [
                {"variable": "depression", "n": 30, "mean": 22.0,
                 "sd": 4.5, "unit": unit}]},
        ],
    }
    (scale_fixture / f"{study_id}_extraction.json").write_text(
        json.dumps(study), encoding="utf-8"
    )
auto_merged = merge_studies([scale_fixture], mode="auto")
check("auto mode uses smd for incompatible scales",
      auto_merged["outcomes"]["depression"]["effect_mode"] == "smd")
check("auto smd effects produced",
      any(e.get("effect_type") == "SMD"
          for e in auto_merged["outcomes"]["depression"]["continuous_effects"]))

# Effect-size recovery from reported t statistics flows through the merge.
recovery_fixture = fixture / "recovery"
recovery_fixture.mkdir()
for index, t_value in enumerate((2.5, 2.0)):
    study = {
        "study_id": f"R{index}",
        "arms": [
            {"label": "Drug", "continuous": [
                {"variable": "score", "n": 30, "n2": 30,
                 "t_statistic": t_value}]},
            {"label": "Control", "continuous": [
                {"variable": "score", "n": 30, "n2": 30}]},
        ],
    }
    (recovery_fixture / f"R{index}_extraction.json").write_text(
        json.dumps(study), encoding="utf-8"
    )
recovered_merge = merge_studies([recovery_fixture], mode="smd")
check("recovered effect rows",
      len(recovered_merge["outcomes"]["score"]["recovered_effects"]) == 2)
check("recovered pooled",
      recovered_merge["outcomes"]["score"]["pooled_recovered"] is not None)

check("parse target units", parse_target_units(["glucose=mg/dL"]) == {"glucose": "mg/dL"})
try:
    parse_target_units(["glucose"])
    check("bad target unit rejected", False)
except ValueError:
    check("bad target unit rejected", True)

print(f"OK - {PASSED} checks passed")
