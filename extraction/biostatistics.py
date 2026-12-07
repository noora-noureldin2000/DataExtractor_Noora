"""Evidence-synthesis statistics core.

This module turns the heterogeneous ways a study reports an outcome into one
comparable representation:

* continuous summaries -> mean and SD (median/IQR, median/range, SE, CI,
  p-value/t-statistic, change-from-baseline)
* binary summaries     -> OR, RR, RD and their log-scale sampling variances
* cross-type mappings  -> SMD <-> OR, point-biserial r <-> SMD
* physical unit changes -> via :mod:`extraction.units`

Every estimate that relies on an assumption appends a human-readable warning
to the record so the audit trail is never lost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Optional

from config import settings
from extraction import units
from utils.helpers import logger

# ---------------------------------------------------------------------------
# Distribution helpers (pure Python -- the project has no SciPy dependency)
# ---------------------------------------------------------------------------

_NORMAL = NormalDist()

#: Two-sided z multipliers for common confidence levels.
CI_Z = {
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.98: 2.3263478740408408,
    0.99: 2.5758293035489004,
}


def _norm_ppf(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    return _NORMAL.inv_cdf(p)


def _norm_cdf(z: float) -> float:
    return _NORMAL.cdf(z)


def _norm_two_sided_p(z: float) -> float:
    return 2.0 * (1.0 - _norm_cdf(abs(z)))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function."""
    max_iter, eps, fpmin = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(log_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return tail if t <= 0 else 1.0 - tail


def _t_ppf(p: float, df: float) -> float:
    """Inverse Student-t CDF via bisection (robust, dependency-free)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if df > 500:
        return _norm_ppf(p)
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _ci_z(level: float) -> float:
    try:
        return CI_Z[level]
    except KeyError:
        return _norm_ppf(0.5 + level / 2.0)


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------


@dataclass
class DichotomousData:
    group_label: str
    events: int
    total: int
    variable: Optional[str] = None
    source_page: Optional[int] = None
    adjusted: Optional[bool] = None

    @property
    def risk(self) -> float:
        return self.events / self.total if self.total > 0 else 0.0

    @property
    def non_events(self) -> int:
        return self.total - self.events


@dataclass
class ContinuousData:
    group_label: str
    n: int
    variable: Optional[str] = None
    mean: Optional[float] = None
    sd: Optional[float] = None
    median: Optional[float] = None
    q1: Optional[float] = None
    q3: Optional[float] = None
    baseline_mean: Optional[float] = None
    baseline_sd: Optional[float] = None
    post_mean: Optional[float] = None
    post_sd: Optional[float] = None
    mean_change: Optional[float] = None
    sd_change: Optional[float] = None
    data_type: str = "post"
    source_page: Optional[int] = None
    timepoint: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    # New raw inputs used by the wider estimator set.
    unit: Optional[str] = None
    original_unit: Optional[str] = None
    se: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    ci_level: float = 0.95
    iqr: Optional[float] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    p_value: Optional[float] = None
    t_statistic: Optional[float] = None
    converted_from: Optional[str] = None
    adjusted: Optional[bool] = None

    # Non-standard statistics used for effect-size recovery.
    n2: Optional[int] = None
    f_statistic: Optional[float] = None
    df1: Optional[int] = None
    df2: Optional[int] = None
    ms_between: Optional[float] = None
    ms_error: Optional[float] = None
    df_error: Optional[int] = None
    chi2: Optional[float] = None
    covariate_r: Optional[float] = None
    full_sample_sd: Optional[float] = None
    regression_b: Optional[float] = None
    regression_se: Optional[float] = None
    icc: Optional[float] = None
    clusters: Optional[int] = None
    ordinal_counts: Optional[list[int]] = None
    design: Optional[str] = None

    # -- baseline / change helpers --------------------------------------
    def compute_mean_change(self) -> Optional[float]:
        if self.mean_change is not None:
            return self.mean_change
        if self.post_mean is not None and self.baseline_mean is not None:
            change = self.post_mean - self.baseline_mean
            self.warnings.append(
                f"Mean change calculated as Post ({self.post_mean}) - "
                f"Baseline ({self.baseline_mean}) = {change:.2f}"
            )
            return change
        return None

    def compute_sd_change(self, corr: Optional[float] = None) -> Optional[float]:
        if self.sd_change is not None:
            return self.sd_change
        if self.baseline_sd is not None and self.post_sd is not None:
            r = corr if corr is not None else settings.DEFAULT_CORR
            sd_ch = math.sqrt(
                self.baseline_sd**2 + self.post_sd**2
                - 2 * r * self.baseline_sd * self.post_sd
            )
            self.warnings.append(
                f"SD change imputed using Corr={r}: "
                f"sqrt({self.baseline_sd}^2 + {self.post_sd}^2 - "
                f"2*{r}*{self.baseline_sd}*{self.post_sd}) = {sd_ch:.2f}"
            )
            return sd_ch
        return None

    # -- dispersion / validation ---------------------------------------
    def has_dispersion(self) -> bool:
        return any(
            v is not None
            for v in (
                self.sd,
                self.se,
                self.iqr,
                self.sd_change,
                self.t_statistic,
                self.f_statistic,
                self.chi2,
                self.regression_b,
                self.ordinal_counts,
                self.full_sample_sd,
                self.ms_error,
                self.ci_lower if self.ci_upper is not None else None,
                self.q1 if self.q3 is not None else None,
                self.min_value if self.max_value is not None else None,
            )
        )

    def validate(self) -> list[str]:
        issues: list[str] = []
        if self.n is None or self.n <= 0:
            issues.append("Sample size n is missing or non-positive; pooled "
                          "estimates are not trustworthy.")
        if (
            self.mean is None
            and self.median is None
            and self.mean_change is None
            and not self.ordinal_counts
            and not any(
                v is not None
                for v in (
                    self.t_statistic, self.f_statistic, self.chi2,
                    self.regression_b,
                )
            )
        ):
            issues.append("No central tendency reported (mean/median/change).")
        if not self.has_dispersion():
            issues.append(
                "No dispersion reported (SD/SE/CI/IQR/range); this row cannot "
                "be pooled until a spread measure is recovered."
            )
        if (self.data_type or "").lower() in {
            "time_to_event", "time-to-event", "survival", "hr"
        }:
            issues.append(
                "Time-to-event data should not be pooled as a continuous mean "
                "time; censoring biases mean survival. Extract ln(HR) and SE."
            )
        return issues

    # -- summary-statistic conversions ---------------------------------
    def convert_median_iqr(self, method: Optional[str] = None) -> None:
        if self.median is None or self.q1 is None or self.q3 is None:
            return
        if self.n is None:
            self.warnings.append(
                "Cannot convert median/IQR without a sample size."
            )
            return
        method = method or settings.MEDIAN_IQR_METHOD
        mean, sd, warns = estimate_mean_sd_from_median_iqr(
            self.median, self.q1, self.q3, self.n, method=method
        )
        if self.mean is None:
            self.mean = mean
        if self.sd is None:
            self.sd = sd
        self.warnings.extend(warns)

    def convert_median_range(self, method: Optional[str] = None) -> None:
        if (
            self.median is None
            or self.min_value is None
            or self.max_value is None
        ):
            return
        if self.n is None:
            self.warnings.append(
                "Cannot convert median/range without a sample size."
            )
            return
        method = method or settings.MEDIAN_RANGE_METHOD
        mean, sd, warns = estimate_mean_sd_from_median_range(
            self.min_value, self.max_value, self.median, self.n, method=method
        )
        if self.mean is None:
            self.mean = mean
        if self.sd is None:
            self.sd = sd
        self.warnings.extend(warns)

    def convert_se_to_sd(self) -> None:
        if self.se is None:
            return
        if self.n is None or self.n <= 0:
            self.warnings.append("Cannot convert SE to SD without n.")
            return
        self.sd = se_to_sd(self.se, self.n)
        self.warnings.append(
            f"SD = SE * sqrt(n) = {self.se} * sqrt({self.n}) = {self.sd:.3f}"
        )

    def convert_ci_to_sd(self) -> None:
        if self.ci_lower is None or self.ci_upper is None:
            return
        if self.n is None or self.n <= 0:
            self.warnings.append("Cannot convert CI to SD without n.")
            return
        sd, se, warns = ci_to_sd(
            self.ci_lower, self.ci_upper, self.n, level=self.ci_level
        )
        self.se = se
        self.sd = sd
        self.warnings.extend(warns)

    def convert_p_to_sd(
        self, effect: Optional[float] = None, two_sided: bool = True
    ) -> None:
        if self.p_value is None:
            return
        if self.n is None or self.n <= 0:
            self.warnings.append("Cannot convert a p-value to SD without n.")
            return
        effect = effect if effect is not None else (
            self.mean_change or self.mean
        )
        if effect is None:
            self.warnings.append(
                "Cannot convert p-value to SD without an effect estimate."
            )
            return
        sd, se, t, warns = p_to_sd(
            self.p_value, effect, self.n, two_sided=two_sided
        )
        self.se = se
        self.sd = sd
        self.warnings.extend(warns)

    def convert_t_to_sd(self, effect: Optional[float] = None) -> None:
        if self.t_statistic is None:
            return
        if self.n is None or self.n <= 0:
            self.warnings.append("Cannot convert t to SD without n.")
            return
        effect = effect if effect is not None else (
            self.mean_change or self.mean
        )
        if effect is None:
            self.warnings.append(
                "Cannot convert t-statistic to SD without an effect estimate."
            )
            return
        self.sd, self.se = t_to_sd(self.t_statistic, effect, self.n)
        self.warnings.append(
            f"SD derived from t={self.t_statistic}: SE=effect/t, "
            f"SD=SE*sqrt(n)={self.sd:.3f}"
        )

    def normalize_to_mean_sd(self, method: Optional[str] = None) -> bool:
        """Run every available conversion until mean+SD are populated."""
        if self.mean is None and self.ordinal_counts:
            stats = ordinal_group_stats(self.ordinal_counts)
            self.n = int(stats["n"])
            self.mean = stats["mean"]
            self.sd = stats["sd"]
            self.warnings.append(
                f"Ordinal counts converted to mean={self.mean:.3f}, "
                f"SD={self.sd:.3f} (scores 0..{len(self.ordinal_counts) - 1} "
                "assumed equally spaced)."
            )
        if self.mean is not None and self.sd is not None:
            return True
        if self.median is not None and self.q1 is not None and self.q3 is not None:
            self.convert_median_iqr(method)
        if self.mean is None and self.median is not None and (
            self.min_value is not None and self.max_value is not None
        ):
            self.convert_median_range()
        if self.sd is None and self.se is not None:
            self.convert_se_to_sd()
        if self.sd is None and self.ci_lower is not None and self.ci_upper is not None:
            self.convert_ci_to_sd()
        if self.sd is None and self.t_statistic is not None and self.n2 is None:
            self.convert_t_to_sd()
        if self.sd is None and self.p_value is not None and self.n2 is None:
            self.convert_p_to_sd()
        if self.sd is None and self.sd_change is not None:
            self.sd = self.sd_change
        if self.mean is None and self.mean_change is not None:
            self.mean = self.mean_change
        return self.mean is not None and self.sd is not None

    def recover_standardized_effect(
        self, method: str = "logit", clusters: Optional[int] = None
    ) -> Optional[dict[str, object]]:
        """Recover a standardized effect from non-standard statistics.

        Returns a dict with ``effect_type``, ``estimate`` (Hedges' g where
        available), ``se`` and the recovery ``method``, or ``None``.
        """
        n1, n2 = self.n, self.n2
        if not n1 or not n2:
            return None
        if self.mean is not None and self.sd is not None:
            return None
        result: Optional[dict[str, object]] = None
        try:
            if self.t_statistic is not None:
                result = {
                    "effect_type": "SMD", "method": "t statistic",
                    **d_from_t(self.t_statistic, n1, n2),
                }
            elif self.f_statistic is not None and (self.df1 in (None, 1)):
                result = {
                    "effect_type": "SMD", "method": "one-way ANOVA F",
                    **d_from_f_two_groups(self.f_statistic, n1, n2),
                }
            elif self.chi2 is not None:
                result = {
                    "effect_type": "SMD", "method": "chi-square",
                    **d_from_chi2(self.chi2, n1, n2),
                }
            elif self.regression_b is not None and (
                (self.design or "").lower() in {"logistic", "logit"}
                or self.full_sample_sd is not None
            ):
                if (self.design or "").lower() in {"logistic", "logit"}:
                    result = {
                        "effect_type": "SMD",
                        **logistic_b_to_d(self.regression_b, method),
                    }
                    if self.regression_se is not None and self.regression_b:
                        result["se"] = abs(
                            float(result["d"])
                            * self.regression_se
                            / self.regression_b
                        )
                else:
                    result = {
                        "effect_type": "SMD",
                        **d_from_ols_b(
                            self.regression_b, self.full_sample_sd, n1, n2,
                            se_b=self.regression_se,
                        ),
                    }
            if result is None:
                return None
            cluster_count = clusters or self.clusters
            if cluster_count:
                adj = cluster_adjust_d(
                    float(result.get("d", 0.0)), n1 + n2,
                    int(cluster_count), self.icc or settings.DEFAULT_ICC,
                )
                factor = math.sqrt(adj["lambda"])
                for key in ("d", "g", "se"):
                    if key in result and result[key] is not None:
                        result[key] = float(result[key]) * factor
                result["lambda"] = adj["lambda"]
            return result
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            self.warnings.append(f"Effect-size recovery failed: {exc}")
        return None

    def to_median_iqr(self) -> None:
        """Approximate reverse direction (normal-distribution assumption)."""
        if self.mean is None or self.sd is None:
            return
        result = mean_sd_to_median_iqr(self.mean, self.sd)
        self.median = result["median"]
        self.q1 = result["q1"]
        self.q3 = result["q3"]
        self.iqr = result["iqr"]
        self.warnings.extend(result["warnings"])

    # -- units ----------------------------------------------------------
    def convert_unit(
        self, to_unit: str, analyte: Optional[str] = None
    ) -> bool:
        if self.unit is None:
            self.warnings.append(
                f"Unit conversion to '{to_unit}' skipped: source unit unknown."
            )
            return False
        try:
            conv = units.conversion(self.unit, to_unit, analyte)
        except units.UnitConversionError as e:
            self.warnings.append(str(e))
            return False

        level_fields = (
            "mean", "median", "q1", "q3", "min_value", "max_value",
            "baseline_mean", "post_mean", "ci_lower", "ci_upper",
        )
        spread_fields = (
            "sd", "se", "iqr", "baseline_sd", "post_sd", "sd_change",
            "full_sample_sd",
        )
        for name in level_fields:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, conv.apply(value))
        for name in spread_fields:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, conv.apply_dispersion(value))
        # Variances scale with the square of the linear factor.
        for name in ("ms_error", "ms_between"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value * conv.scale**2)
        if self.mean_change is not None:
            # A difference has no offset under an affine conversion.
            self.mean_change *= conv.scale
        if self.regression_b is not None:
            # B is an outcome-unit effect for a treatment dummy.
            self.regression_b *= conv.scale
            if self.regression_se is not None:
                self.regression_se *= abs(conv.scale)

        self.original_unit = self.original_unit or self.unit
        self.converted_from = (
            f"{self.original_unit} -> {conv.to_unit} "
            f"(scale={conv.scale:.6g}, offset={conv.offset:.6g})"
        )
        self.unit = conv.to_unit
        self.warnings.extend(conv.warnings)
        return True

    def check_baseline_discrepancy(self) -> None:
        if self.baseline_mean is not None and self.post_mean is not None:
            if abs(self.baseline_mean) < 1e-9 and abs(self.post_mean) > 1e-9:
                self.warnings.append(
                    "Baseline is effectively zero; using Post-intervention mean."
                )
                self.mean = self.post_mean
                self.sd = self.post_sd
                self.data_type = "post"


@dataclass
class Arm:
    label: str
    population: Optional[str] = None
    continuous: list[ContinuousData] = field(default_factory=list)
    dichotomous: list[DichotomousData] = field(default_factory=list)


@dataclass
class ExtractionResult:
    study_id: str
    nct_number: Optional[str] = None
    arms: list[Arm] = field(default_factory=list)
    population_filter: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    sensitivity_analysis_needed: bool = False

    def check_mixed_data_types(self) -> None:
        data_types_used = set()
        for arm in self.arms:
            for cd in arm.continuous:
                data_types_used.add(cd.data_type)
        if "change" in data_types_used and "post" in data_types_used:
            self.sensitivity_analysis_needed = True
            self.warnings.append(
                "MIXED: Both 'Change' and 'Post-intervention' data detected. "
                "When standardizing via SMD, run a Sensitivity Analysis by "
                "removing Post-intervention studies to check stability."
            )

    def check_bias_unequal_baselines(self) -> None:
        if len(self.arms) < 2:
            return
        baselines = []
        for arm in self.arms:
            for cd in arm.continuous:
                if cd.baseline_mean is not None:
                    baselines.append((arm.label, cd.baseline_mean))
        if len(baselines) >= 2:
            vals = [b[1] for b in baselines]
            diff = abs(vals[0] - vals[1])
            if diff > 0.5 * (abs(vals[0]) + abs(vals[1])) / 2:
                self.warnings.append(
                    f"BIAS WARNING: Unequal baselines detected ({baselines[0][0]}: "
                    f"{vals[0]}, {baselines[1][0]}: {vals[1]}). Extracting "
                    "Post-intervention data may produce misleading results. "
                    "Consider adjusting for baseline imbalance."
                )

    def check_dispersion(self) -> None:
        for arm in self.arms:
            for cd in arm.continuous:
                for issue in cd.validate():
                    self.warnings.append(
                        f"{arm.label} / {cd.variable or 'outcome'}: {issue}"
                    )


# ---------------------------------------------------------------------------
# Continuous estimators
# ---------------------------------------------------------------------------


def _validate_n(n: int, minimum: int = 2) -> None:
    if n is None or n < minimum:
        raise ValueError(f"n must be >= {minimum}, got {n}")


def estimate_mean_sd_from_median_iqr(
    median: float,
    q1: float,
    q3: float,
    n: int,
    method: str = "luo",
) -> tuple[float, float, list[str]]:
    """Estimate mean and SD from median and interquartile range.

    Methods:
        ``legacy``    previous repo behaviour (n>25 -> median).
        ``cochrane``  mean = median, SD = IQR / 1.35.
        ``wan``       mean = (Q1 + m + Q3) / 3, quantile-based SD.
        ``luo``       sample-size weighted mean, quantile-based SD.
    """
    method = (method or "luo").lower()
    if q3 < q1:
        raise ValueError("q3 must be >= q1")
    iqr = q3 - q1
    warnings: list[str] = []

    if method == "legacy":
        mean = median if n > 25 else (q1 + median + q3) / 3.0
        sd = iqr / 1.35
        warnings.append(
            f"Legacy median/IQR estimator (n={n}): mean={mean:.3f}, "
            f"SD=IQR/1.35={sd:.3f}."
        )
        return mean, sd, warnings

    if method == "cochrane":
        mean = median
        sd = iqr / 1.35
        warnings.append(
            f"Cochrane median/IQR estimator: mean=median={mean:.3f}, "
            f"SD=IQR/1.35={sd:.3f}."
        )
        return mean, sd, warnings

    if method in {"wan", "luo"}:
        if n is None or n < 2:
            warnings.append(
                "Wan/Luo estimator needs n >= 2; falling back to Cochrane."
            )
            return estimate_mean_sd_from_median_iqr(
                median, q1, q3, n, method="cochrane"
            )
        scale = 2.0 * _norm_ppf((0.75 * n - 0.125) / (n + 0.25))
        sd = iqr / scale
        if method == "wan":
            mean = (q1 + median + q3) / 3.0
        else:
            mean = (
                (0.7 + 0.39 / n) * ((q1 + q3) / 2.0)
                + (0.3 - 0.39 / n) * median
            )
        warnings.append(
            f"{method.capitalize()} median/IQR estimator: mean={mean:.3f}, "
            f"SD=IQR/{scale:.4f}={sd:.3f} (normality assumed)."
        )
        return mean, sd, warnings

    raise ValueError(
        f"Unknown median/IQR method '{method}'. "
        "Choose legacy, cochrane, wan, or luo."
    )


def estimate_mean_sd_from_median_range(
    minimum: float,
    maximum: float,
    median: float,
    n: int,
    method: str = "luo",
) -> tuple[float, float, list[str]]:
    """Estimate mean and SD from min, max, median and n."""
    method = (method or "luo").lower()
    if maximum < minimum:
        raise ValueError("maximum must be >= minimum")
    rng = maximum - minimum
    a, b, m = minimum, maximum, median
    warnings: list[str] = []

    if method == "hozo":
        if n > 25:
            mean = m
            sd = rng / 4.0 if n <= 70 else rng / 6.0
        else:
            mean = (a + 2.0 * m + b) / 4.0
            if n <= 15:
                sd = math.sqrt(((a - 2.0 * m + b) ** 2) / 4.0 + rng**2 / 12.0)
            elif n <= 70:
                sd = rng / 4.0
            else:
                sd = rng / 6.0
        warnings.append(
            f"Hozo median/range estimator (n={n}): mean={mean:.3f}, SD={sd:.3f}."
        )
        return mean, sd, warnings

    if method in {"wan", "luo", "walter_yao"}:
        if n is None or n < 2:
            warnings.append(
                "Range estimator needs n >= 2; falling back to Hozo."
            )
            return estimate_mean_sd_from_median_range(
                minimum, maximum, median, n, method="hozo"
            )
        scale = 2.0 * _norm_ppf((n - 0.375) / (n + 0.25))
        sd = rng / scale
        if method == "luo":
            w = n**0.75
            mean = (4.0 / (4.0 + w)) * ((a + b) / 2.0) + (
                w / (4.0 + w)
            ) * m
        else:
            mean = (a + 2.0 * m + b) / 4.0
        if method == "walter_yao":
            warnings.append(
                "Walter & Yao selected; this implementation uses the Wan "
                "range estimator as a documented approximation."
            )
        warnings.append(
            f"{method.capitalize()} median/range estimator: mean={mean:.3f}, "
            f"SD=range/{scale:.4f}={sd:.3f} (normality assumed)."
        )
        return mean, sd, warnings

    raise ValueError(
        f"Unknown median/range method '{method}'. "
        "Choose hozo, wan, luo, or walter_yao."
    )


def se_to_sd(se: float, n: int) -> float:
    if se < 0:
        raise ValueError("SE must be non-negative")
    _validate_n(n, minimum=1)
    return se * math.sqrt(n)


def _sd_from_se(se: float, n: int, n2: Optional[int] = None) -> float:
    """SD from SE for one group (n2 None) or a two-group difference."""
    if n2 is None:
        return se_to_sd(se, n)
    if n <= 0 or n2 <= 0:
        raise ValueError("group sizes must be positive")
    return se / math.sqrt(1.0 / n + 1.0 / n2)


def se_from_ci(
    lower: float, upper: float, n: int, level: float = 0.95
) -> tuple[float, list[str]]:
    """Return the standard error implied by a confidence interval."""
    if upper < lower:
        raise ValueError("upper CI bound must be >= lower bound")
    warnings: list[str] = []
    if n < 60:
        df = n - 1
        tcrit = _t_ppf(0.5 + level / 2.0, df)
        se = (upper - lower) / (2.0 * tcrit)
        warnings.append(
            f"Small sample (n={n}): CI -> SE used t(df={df})={tcrit:.4f} "
            f"instead of a normal z."
        )
    else:
        z = _ci_z(level)
        se = (upper - lower) / (2.0 * z)
        warnings.append(
            f"CI -> SE used z({level:.0%})={z:.4f}."
        )
    return se, warnings


def ci_to_sd(
    lower: float, upper: float, n: int, level: float = 0.95
) -> tuple[float, float, list[str]]:
    se, warnings = se_from_ci(lower, upper, n, level)
    sd = se_to_sd(se, n)
    warnings.append(f"SD = SE * sqrt(n) = {se:.4f} * sqrt({n}) = {sd:.4f}.")
    return sd, se, warnings


def p_to_sd(
    p: float,
    effect: float,
    n: int,
    df: Optional[int] = None,
    two_sided: bool = True,
    n2: Optional[int] = None,
) -> tuple[float, float, float, list[str]]:
    """Convert an exact p-value plus effect estimate into SD.

    Pass ``n2`` for a two-group mean difference (``df`` then usually equals
    ``n + n2 - 2``); leave it ``None`` for a single group.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p-value must be in (0, 1)")
    if effect == 0:
        raise ValueError("effect estimate must be non-zero")
    df = df if df is not None else (n + n2 - 2 if n2 else n - 1)
    target = 1.0 - (p / 2.0 if two_sided else p)
    tcrit = _t_ppf(target, df)
    se = abs(effect) / tcrit
    sd = _sd_from_se(se, n, n2)
    warnings = [
        f"p={p} -> t(df={df})={tcrit:.4f}; SE=effect/t={se:.4f}; "
        f"SD={sd:.4f}."
    ]
    return sd, se, tcrit, warnings


def t_to_sd(
    t: float, effect: float, n: int, n2: Optional[int] = None
) -> tuple[float, float]:
    if t == 0:
        raise ValueError("t-statistic must be non-zero")
    se = abs(effect / t)
    return _sd_from_se(se, n, n2), se


def mean_sd_to_median_iqr(mean: float, sd: float) -> dict[str, float | list[str]]:
    """Approximate median/IQR from mean/SD (normal-distribution assumption)."""
    if sd < 0:
        raise ValueError("SD must be non-negative")
    return {
        "median": mean,
        "q1": mean - 0.6744897501960817 * sd,
        "q3": mean + 0.6744897501960817 * sd,
        "iqr": 1.3489795003921634 * sd,
        "warnings": [
            "Mean/SD -> median/IQR assumes a symmetric normal distribution; "
            "the result is an approximation and should be flagged as such."
        ],
    }


def convert_median_iqr_to_mean_sd(
    median: float, q1: float, q3: float, n: int
) -> tuple[float, float]:
    """Backwards-compatible wrapper around the legacy estimator."""
    mean, sd, _ = estimate_mean_sd_from_median_iqr(
        median, q1, q3, n, method="legacy"
    )
    return mean, sd


def combine_groups(
    means: list[float], sds: list[float], ns: list[int]
) -> dict[str, float]:
    """Combine several independent groups into one mean and SD."""
    if not (len(means) == len(sds) == len(ns)):
        raise ValueError("means, sds and ns must be the same length")
    if not means or any(n <= 0 for n in ns):
        raise ValueError("each group needs a positive n")
    total_n = sum(ns)
    combined_mean = sum(n * m for n, m in zip(ns, means)) / total_n
    within = sum((n - 1) * s**2 for n, s in zip(ns, sds))
    between = sum(n * (m - combined_mean) ** 2 for n, m in zip(ns, means))
    if total_n > 1:
        combined_sd = math.sqrt((within + between) / (total_n - 1))
    else:
        combined_sd = 0.0
    return {"n": total_n, "mean": combined_mean, "sd": combined_sd}


def sd_to_sem(sd: float, n: int) -> float:
    """Standard error of the mean from an SD."""
    _validate_n(n, minimum=1)
    return sd / math.sqrt(n)


def classify_effect_family(
    exposure_type: str, outcome_type: str
) -> dict[str, object]:
    """Route an exposure/outcome pair to the appropriate effect measures."""
    binary = {"binary", "dichotomous", "disease", "event", "case"}
    continuous = {"continuous", "quantitative", "scale", "mean"}

    def _kind(value: str) -> str:
        key = value.strip().lower()
        if key in binary:
            return "binary"
        if key in continuous:
            return "continuous"
        raise ValueError(
            f"Unknown type '{value}'; use 'binary' or 'continuous'."
        )

    exposure = _kind(exposure_type)
    outcome = _kind(outcome_type)
    if exposure == "binary" and outcome == "binary":
        return {
            "family": "binary-binary",
            "recommended_effect": ["OR", "RR", "RD"],
            "notes": "Use 2x2 counts; add 0.5 when a cell is zero.",
        }
    if exposure == "binary" and outcome == "continuous":
        return {
            "family": "binary-continuous",
            "recommended_effect": ["MD", "SMD"],
            "notes": "Normalize to mean +/- SD; use SMD for different scales.",
        }
    if exposure == "continuous" and outcome == "binary":
        return {
            "family": "continuous-binary",
            "recommended_effect": ["OR per SD", "SMD->OR"],
            "notes": "Convert SMD to OR with ln(OR) = (pi/sqrt(3)) * SMD.",
        }
    return {
        "family": "continuous-continuous",
        "recommended_effect": ["Pearson r", "standardized beta"],
        "notes": "Use r -> d for a dichotomized exposure, or B* = B*(SDx/SDy).",
    }


def describe_sample(values: list[float], level: float = 0.95) -> dict[str, float]:
    """Summarise raw patient-level values entered as a list."""
    data = [float(v) for v in values]
    n = len(data)
    if n < 2:
        raise ValueError("at least two values are required")
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / (n - 1)
    sd = math.sqrt(variance)
    sem = sd / math.sqrt(n)
    z = _ci_z(level)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "variance": variance,
        "sum": sum(data),
        "sem": sem,
        "margin_of_error": z * sem,
        "ci_lower": mean - z * sem,
        "ci_upper": mean + z * sem,
    }


# ---------------------------------------------------------------------------
# Standardized effect sizes
# ---------------------------------------------------------------------------


def pooled_sd(sd1: float, n1: int, sd2: float, n2: int) -> float:
    if n1 + n2 <= 2:
        raise ValueError("pooled SD needs n1 + n2 > 2")
    return math.sqrt(
        ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2)
    )


def smd(
    mean1: float,
    sd1: float,
    n1: int,
    mean2: float,
    sd2: float,
    n2: int,
    hedges: bool = True,
    level: float = 0.95,
) -> dict[str, float]:
    """Standardized mean difference (Cohen's d and Hedges' g) with CI."""
    sp = pooled_sd(sd1, n1, sd2, n2)
    if sp == 0:
        raise ValueError("pooled SD is zero")
    d = (mean1 - mean2) / sp
    j = hedges_j(n1, n2) if hedges else 1.0
    g = d * j
    v_d = (n1 + n2) / (n1 * n2) + d**2 / (2.0 * (n1 + n2))
    v_g = v_d * j * j
    se = math.sqrt(v_g)
    z = _ci_z(level)
    return {
        "d": d,
        "g": g,
        "se": se,
        "v_d": v_d,
        "v_g": v_g,
        "ci_lower": g - z * se,
        "ci_upper": g + z * se,
        "pooled_sd": sp,
        "hedges_j": j,
    }


def mean_difference(
    mean1: float,
    sd1: float,
    n1: int,
    mean2: float,
    sd2: float,
    n2: int,
    level: float = 0.95,
) -> dict[str, float]:
    estimate = mean1 - mean2
    se = math.sqrt(sd1**2 / n1 + sd2**2 / n2)
    z = _ci_z(level)
    return {
        "estimate": estimate,
        "se": se,
        "ci_lower": estimate - z * se,
        "ci_upper": estimate + z * se,
    }


# ---------------------------------------------------------------------------
# Binary outcomes
# ---------------------------------------------------------------------------


@dataclass
class EffectEstimate:
    measure: str
    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    z: float
    p_value: float
    log_estimate: Optional[float] = None
    log_se: Optional[float] = None
    warnings: list[str] = field(default_factory=list)


def _log_effect(
    measure: str,
    log_estimate: float,
    log_se: float,
    level: float,
    warnings: list[str],
) -> EffectEstimate:
    zcrit = _ci_z(level)
    z = log_estimate / log_se if log_se > 0 else 0.0
    return EffectEstimate(
        measure=measure,
        estimate=math.exp(log_estimate),
        se=math.exp(log_estimate) * log_se,
        ci_lower=math.exp(log_estimate - zcrit * log_se),
        ci_upper=math.exp(log_estimate + zcrit * log_se),
        z=z,
        p_value=_norm_two_sided_p(z),
        log_estimate=log_estimate,
        log_se=log_se,
        warnings=warnings,
    )


def two_by_two(
    events_exp: int,
    total_exp: int,
    events_ctrl: int,
    total_ctrl: int,
    correction: float = 0.5,
    level: float = 0.95,
) -> dict[str, EffectEstimate]:
    """Unadjusted OR, RR and RD from a 2x2 table."""
    if total_exp <= 0 or total_ctrl <= 0:
        raise ValueError("group totals must be positive")
    if not (0 <= events_exp <= total_exp):
        raise ValueError("events_exp must be between 0 and total_exp")
    if not (0 <= events_ctrl <= total_ctrl):
        raise ValueError("events_ctrl must be between 0 and total_ctrl")

    a = float(events_exp)
    n1 = float(total_exp)
    c = float(events_ctrl)
    n0 = float(total_ctrl)
    b = n1 - a
    d = n0 - c

    warnings: list[str] = []
    corrected = False
    if min(a, b, c, d) == 0:
        a, b, c, d = a + correction, b + correction, c + correction, d + correction
        corrected = True
        warnings.append(
            f"Zero cell detected; added {correction} continuity correction "
            "to all four cells."
        )

    risk_exp = a / (a + b)
    risk_ctrl = c / (c + d)

    or_ = (a * d) / (b * c)
    se_ln_or = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    or_est = _log_effect("OR", math.log(or_), se_ln_or, level, list(warnings))

    rr = risk_exp / risk_ctrl
    se_ln_rr = math.sqrt(
        1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    )
    rr_est = _log_effect("RR", math.log(rr), se_ln_rr, level, list(warnings))

    rd = risk_exp - risk_ctrl
    se_rd = math.sqrt(
        risk_exp * (1 - risk_exp) / (a + b)
        + risk_ctrl * (1 - risk_ctrl) / (c + d)
    )
    zcrit = _ci_z(level)
    z_rd = rd / se_rd if se_rd > 0 else 0.0
    rd_est = EffectEstimate(
        measure="RD",
        estimate=rd,
        se=se_rd,
        ci_lower=rd - zcrit * se_rd,
        ci_upper=rd + zcrit * se_rd,
        z=z_rd,
        p_value=_norm_two_sided_p(z_rd),
        warnings=list(warnings),
    )

    for eff in (or_est, rr_est, rd_est):
        eff.warnings.append(f"Continuity correction applied: {corrected}.")
    return {"or": or_est, "rr": rr_est, "rd": rd_est}


def log_effect_from_ci(
    lower: float,
    upper: float,
    level: float = 0.95,
    measure: str = "effect",
) -> tuple[float, float, list[str]]:
    """Derive log-scale estimate and SE from a ratio CI."""
    if lower <= 0 or upper <= 0:
        raise ValueError("ratio CI bounds must be positive")
    z = _ci_z(level)
    log_est = (math.log(lower) + math.log(upper)) / 2.0
    se = (math.log(upper) - math.log(lower)) / (2.0 * z)
    return log_est, se, [
        f"{measure}: ln(estimate) from CI midpoint, log SE from CI width."
    ]


def pool_log_effects(
    effects: list[float], standard_errors: list[float]
) -> dict[str, float]:
    """Inverse-variance pooling on the log scale (subgroups or studies)."""
    if len(effects) != len(standard_errors):
        raise ValueError("effects and standard_errors must be the same length")
    if not effects:
        raise ValueError("nothing to pool")
    weights = [1.0 / se**2 for se in standard_errors]
    total = sum(weights)
    estimate = sum(w * e for w, e in zip(weights, effects)) / total
    se = math.sqrt(1.0 / total)
    return {"estimate": estimate, "se": se, "weights": weights}


def or_to_rr(or_: float, control_risk: float) -> float:
    """Convert OR to RR given the control-group risk (Zhang & Yu)."""
    if not 0.0 <= control_risk <= 1.0:
        raise ValueError("control_risk must be in [0, 1]")
    return or_ / ((1.0 - control_risk) + control_risk * or_)


def rr_to_or(rr: float, control_risk: float) -> float:
    if not 0.0 <= control_risk < 1.0:
        raise ValueError("control_risk must be in [0, 1)")
    return rr * (1.0 - control_risk) / (1.0 - rr * control_risk)


def hr_to_rr(hr: float, control_risk: float) -> float:
    """HR -> RR under proportional hazards with a known baseline risk."""
    if hr <= 0:
        raise ValueError("HR must be positive")
    if not 0.0 < control_risk < 1.0:
        raise ValueError("control_risk must be in (0, 1)")
    # S1 = S0^HR  =>  risk1 = 1 - (1 - risk0)^HR
    return (1.0 - (1.0 - control_risk) ** hr) / control_risk


def hr_to_rr_sqrt(hr: float) -> float:
    """Rough HR -> RR approximation (VanderWeele square-root rule)."""
    if hr <= 0:
        raise ValueError("HR must be positive")
    return math.sqrt(hr)


def hr_to_or(hr: float, control_risk: float) -> float:
    """HR -> OR by way of an RR, given the control-group risk."""
    return rr_to_or(hr_to_rr(hr, control_risk), control_risk)


def hr_from_observed_expected(
    observed: float, expected: float, variance: Optional[float] = None
) -> dict[str, float]:
    """Tierney et al. HR reconstruction from observed/expected events."""
    if expected <= 0:
        raise ValueError("expected events must be positive")
    v = variance if variance is not None else expected
    log_hr = (observed - expected) / v
    se = 1.0 / math.sqrt(v)
    return {"log_hr": log_hr, "hr": math.exp(log_hr), "se": se}


# ---------------------------------------------------------------------------
# Cross-type conversions
# ---------------------------------------------------------------------------


def smd_to_or(d: float) -> float:
    return math.exp((math.pi / math.sqrt(3.0)) * d)


def or_to_smd(or_: float) -> float:
    if or_ <= 0:
        raise ValueError("OR must be positive")
    return math.log(or_) * math.sqrt(3.0) / math.pi


def point_biserial_to_d(r: float) -> float:
    if not -1.0 < r < 1.0:
        raise ValueError("r must be in (-1, 1)")
    return 2.0 * r / math.sqrt(1.0 - r * r)


def d_to_point_biserial(d: float) -> float:
    return d / math.sqrt(d * d + 4.0)


def r_to_d(
    r: float,
    sdx: Optional[float] = None,
    delta: Optional[float] = None,
) -> dict[str, float | str]:
    """Convert a correlation to a standardized mean difference.

    With exposure SD (``sdx``) and contrast (``delta``) the continuous-exposure
    formula ``d = r * delta / sdx`` is used; otherwise the point-biserial
    formula is used.
    """
    if sdx is not None and delta is not None:
        if sdx <= 0:
            raise ValueError("sdx must be positive")
        return {
            "d": r * delta / sdx,
            "method": "continuous-exposure r -> d (d = r * delta / sdx)",
        }
    return {
        "d": point_biserial_to_d(r),
        "method": "point-biserial r -> d (equal group sizes assumed)",
    }


def b_to_beta(b: float, sdx: float, sdy: float) -> tuple[float, float]:
    """Unstandardized -> standardized regression coefficient and its scale."""
    if sdx < 0 or sdy <= 0:
        raise ValueError("SD values must be non-negative (SD_Y > 0)")
    factor = sdx / sdy
    return b * factor, factor


# ---------------------------------------------------------------------------
# Effect-size recovery from non-standard statistics (Campbell/Cochrane suite)
# ---------------------------------------------------------------------------


def hedges_j(n1: int, n2: int) -> float:
    """Small-sample correction factor for Hedges' g."""
    df = n1 + n2 - 2
    if df <= 0:
        raise ValueError("Hedges' j needs n1 + n2 > 2")
    return 1.0 - 3.0 / (4.0 * df - 1.0)


def d_from_t(t: float, n1: int, n2: int) -> dict[str, float]:
    """Cohen's d from an independent-samples t statistic (unequal n allowed)."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError("group sizes must be positive")
    d = t * math.sqrt((n1 + n2) / (n1 * n2))
    j = hedges_j(n1, n2)
    g = d * j
    return {
        "d": d,
        "g": g,
        "hedges_j": j,
        "se": math.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2))),
    }


def d_from_f_two_groups(F: float, n1: int, n2: int) -> dict[str, float]:
    """Cohen's d from a one-way ANOVA F with df_num = 1 (two groups)."""
    if F < 0:
        raise ValueError("F must be non-negative")
    return d_from_t(math.sqrt(F), n1, n2)


def d_from_f_multi_group(
    F: float, ms_between: float, mean1: float, mean2: float
) -> dict[str, float]:
    """Cohen's d when a multi-group ANOVA gives MS_between and F."""
    if F <= 0 or ms_between <= 0:
        raise ValueError("F and MS_between must be positive")
    sp = math.sqrt(ms_between / F)
    return {"d": (mean1 - mean2) / sp, "pooled_sd": sp}


def pooled_sd_from_ancova(
    ms_error: float, df_error: int, covariate_r: float
) -> float:
    """Pooled SD recovered from an ANCOVA error term and covariate r."""
    if df_error <= 2:
        raise ValueError("df_error must be > 2")
    if not -1.0 < covariate_r < 1.0:
        raise ValueError("covariate_r must be in (-1, 1)")
    return math.sqrt(
        (ms_error / (1.0 - covariate_r**2))
        * ((df_error - 1.0) / (df_error - 2.0))
    )


def pooled_sd_from_two_way_anova(
    ms_error: float,
    df_error: int,
    df_b: int,
    df_ab: int,
    f_b: float,
    f_ab: float,
    include_b: bool = True,
) -> float:
    """Pooled SD from a two-way ANOVA, optionally keeping the B-factor variance."""
    ss_b = f_b * ms_error * df_b
    ss_ab = f_ab * ms_error * df_ab
    ss_error = ms_error * df_error
    if include_b:
        return math.sqrt(
            (ss_b + ss_ab + ss_error) / (df_b + df_ab + df_error)
        )
    return math.sqrt((ss_ab + ss_error) / (df_ab + df_error))


def d_from_chi2(chi2: float, n1: int, n2: int) -> dict[str, float]:
    """Cohen's d from a 2x2 chi-square test (last resort)."""
    n = n1 + n2
    if chi2 < 0 or n <= chi2:
        raise ValueError("chi2 must be non-negative and smaller than total n")
    d = 2.0 * math.sqrt(chi2 / (n - chi2))
    j = hedges_j(n1, n2)
    v_d = d * d / chi2
    return {
        "d": d,
        "g": d * j,
        "hedges_j": j,
        "v_d": v_d,
        "se": math.sqrt(v_d),
    }


def d_from_ols_b(
    b: float,
    full_sample_sd: float,
    n1: int,
    n2: int,
    se_b: Optional[float] = None,
) -> dict[str, float]:
    """Cohen's d from an OLS treatment-dummy coefficient and outcome SD."""
    n = n1 + n2
    if n <= 2:
        raise ValueError("n1 + n2 must be > 2")
    variance = full_sample_sd**2
    pooled_variance = (
        variance * (n - 1) - b**2 * n1 * n2 / n
    ) / (n - 2)
    if pooled_variance <= 0:
        raise ValueError("non-positive pooled variance; check B and SD")
    sp = math.sqrt(pooled_variance)
    d = b / sp
    result = {"d": d, "pooled_sd": sp}
    if se_b is not None and b != 0:
        result["v_d"] = (d * se_b / b) ** 2
        result["se"] = abs(d * se_b / b)
    return result


def group_sd_x(n1: int, n2: int) -> float:
    """SD of a 0/1 treatment dummy (for standardizing a binary predictor)."""
    return math.sqrt(n1 * n2) / (n1 + n2)


def beta_to_b(beta: float, sdx: float) -> float:
    """Unstandardize a regression coefficient: B = beta * SD_X."""
    return beta * sdx


def logistic_b_to_d(
    b: float, method: str = "logit"
) -> dict[str, float | str]:
    """Convert a logistic regression coefficient (log OR) to Cohen's d."""
    method = method.lower()
    if method == "logit":
        return {
            "d": b * math.sqrt(3.0) / math.pi,
            "method": "logit (d = B * sqrt(3)/pi)",
        }
    if method == "cox":
        return {"d": b / 1.65, "method": "Cox logit (d = B / 1.65)"}
    if method == "probit":
        return {
            "d": b,
            "method": "probit (latent-scale coefficient already in SD units)",
        }
    raise ValueError("method must be 'logit', 'cox', or 'probit'")


def d_from_probit_diff(z1: float, z2: float) -> float:
    """Probit difference between two event probabilities."""
    return z1 - z2


def r_to_d_unequal(r: float, n1: int, n2: int) -> float:
    """Point-biserial r -> d when group sizes are unequal."""
    if not -1.0 < r < 1.0:
        raise ValueError("r must be in (-1, 1)")
    p = n1 / (n1 + n2)
    return r / math.sqrt((1.0 - r * r) * p * (1.0 - p))


def r_to_smd_continuous(
    r: float, n: int, exposure_sd: float, exposure_contrast: float
) -> float:
    """Pearson r -> SMD for a continuous exposure with a known contrast."""
    if not -1.0 < r < 1.0:
        raise ValueError("r must be in (-1, 1)")
    if exposure_sd <= 0 or exposure_contrast <= 0:
        raise ValueError("exposure_sd and exposure_contrast must be positive")
    return (
        r
        * math.sqrt((n - 2.0) / (1.0 - r * r))
        * exposure_sd
        / exposure_contrast
    )


def fisher_z(r: float) -> float:
    if not -1.0 < r < 1.0:
        raise ValueError("r must be in (-1, 1)")
    return 0.5 * math.log((1.0 + r) / (1.0 - r))


def fisher_z_to_r(z: float) -> float:
    e2z = math.exp(2.0 * z)
    return (e2z - 1.0) / (e2z + 1.0)


def fisher_z_se(n: int) -> float:
    if n <= 3:
        raise ValueError("Fisher z SE needs n > 3")
    return 1.0 / math.sqrt(n - 3)


def pool_fisher_z(zs: list[float], ns: list[int]) -> dict[str, float]:
    """Inverse-variance pooling of Fisher z values."""
    if len(zs) != len(ns) or not zs:
        raise ValueError("zs and ns must be non-empty and the same length")
    weights = [n - 3 for n in ns]
    total = sum(weights)
    pooled = sum(w * z for w, z in zip(weights, zs)) / total
    se = 1.0 / math.sqrt(total)
    return {
        "z": pooled,
        "se": se,
        "r": fisher_z_to_r(pooled),
        "ci_lower": fisher_z_to_r(pooled - 1.959963984540054 * se),
        "ci_upper": fisher_z_to_r(pooled + 1.959963984540054 * se),
    }


def ordinal_group_stats(counts: list[int]) -> dict[str, float]:
    """Mean and SD of an ordinal distribution with scores 0..k."""
    if not counts or sum(counts) < 2:
        raise ValueError("ordinal counts must contain at least two observations")
    n = sum(counts)
    mean = sum(i * f for i, f in enumerate(counts)) / n
    variance = sum(f * (i - mean) ** 2 for i, f in enumerate(counts)) / (n - 1)
    return {"n": n, "mean": mean, "sd": math.sqrt(variance)}


def pretest_posttest_d(
    mean_change1: float,
    mean_change2: float,
    sd1: float,
    sd2: float,
    n1: int,
    n2: int,
    method: str = "pre",
    sd1_post: Optional[float] = None,
    sd2_post: Optional[float] = None,
) -> dict[str, float]:
    """Morris-style difference-in-differences d for pretest/posttest designs."""
    method = method.lower()
    if method == "pre":
        sp = pooled_sd(sd1, n1, sd2, n2)
    elif method == "post":
        if sd1_post is None or sd2_post is None:
            raise ValueError("post SDs are required for method='post'")
        sp = pooled_sd(sd1_post, n1, sd2_post, n2)
    elif method == "average":
        v1 = sd1**2 if sd1_post is None else (sd1**2 + sd1_post**2) / 2.0
        v2 = sd2**2 if sd2_post is None else (sd2**2 + sd2_post**2) / 2.0
        sp = math.sqrt(
            ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        )
    else:
        raise ValueError("method must be 'pre', 'post', or 'average'")
    if sp == 0:
        raise ValueError("pooled SD is zero")
    return {"d": (mean_change1 - mean_change2) / sp, "pooled_sd": sp}


def cluster_adjust_d(
    d: float, n: int, clusters: int, icc: float = 0.20
) -> dict[str, float]:
    """What Works Clearinghouse cluster adjustment to a standardized effect."""
    if n <= 1 or clusters <= 0:
        raise ValueError("n must be > 1 and clusters positive")
    if not 0.0 <= icc < 1.0:
        raise ValueError("icc must be in [0, 1)")
    lam = 1.0 - (2.0 * (n / clusters) * icc) / (n - 1)
    if lam < 0:
        raise ValueError("cluster adjustment is negative; check n, clusters, icc")
    return {"d": d * math.sqrt(lam), "lambda": lam}


def corr_from_change_sds(
    sd_baseline: float, sd_final: float, sd_change: float
) -> dict[str, float]:
    """Back-calculate the within-group correlation from three SDs."""
    denominator = 2.0 * sd_baseline * sd_final
    if denominator == 0:
        raise ValueError("baseline/final SDs must be non-zero")
    r = (
        sd_baseline**2 + sd_final**2 - sd_change**2
    ) / denominator
    warnings = []
    if not -1.0 <= r <= 1.0:
        warnings.append(
            "Back-calculated correlation falls outside [-1, 1]; check the SDs."
        )
    return {"r": max(-1.0, min(1.0, r)), "warnings": warnings}  # type: ignore[dict-item]


def pooled_sd_from_full_sample(
    full_sample_sd: float,
    mean1: float,
    mean2: float,
    n1: int,
    n2: int,
) -> float:
    """Recover the pooled within-group SD from a full-sample SD."""
    n = n1 + n2
    if n <= 2:
        raise ValueError("n1 + n2 must be > 2")
    value = (
        ((n - 1.0) / (n - 2.0)) * full_sample_sd**2
        - ((mean1 - mean2) ** 2 * n1 * n2) / (n * (n - 2.0))
    )
    if value <= 0:
        raise ValueError("non-positive pooled variance; check SD and means")
    return math.sqrt(value)


def geometric_mean_sd(
    geometric_mean: float,
    ci_lower: float,
    ci_upper: float,
    n: int,
    level: float = 0.95,
) -> dict[str, float]:
    """Derive log-scale mean and SD from a geometric mean and CI."""
    if geometric_mean <= 0 or ci_lower <= 0 or ci_upper <= 0:
        raise ValueError("geometric mean and CI limits must be positive")
    z = _ci_z(level)
    log_mean = math.log(geometric_mean)
    log_se = (math.log(ci_upper) - math.log(ci_lower)) / (2.0 * z)
    return {
        "log_mean": log_mean,
        "log_se": log_se,
        "log_sd": log_se * math.sqrt(n),
    }


def ratio_of_means(
    mean1: float,
    mean2: float,
    sd1: float,
    n1: int,
    sd2: float,
    n2: int,
    level: float = 0.95,
) -> dict[str, float]:
    """Ratio of means on the log scale with a CI."""
    if mean1 <= 0 or mean2 <= 0:
        raise ValueError("means must be positive for a ratio")
    log_ratio = math.log(mean1) - math.log(mean2)
    se = math.sqrt((sd1 / mean1) ** 2 / n1 + (sd2 / mean2) ** 2 / n2)
    z = _ci_z(level)
    return {
        "estimate": math.exp(log_ratio),
        "log_estimate": log_ratio,
        "se": se,
        "ci_lower": math.exp(log_ratio - z * se),
        "ci_upper": math.exp(log_ratio + z * se),
    }


def sd_change_from_corr(
    sd_baseline: float, sd_final: float, corr: float
) -> float:
    """SD of change from baseline/final SDs and their correlation."""
    if not -1.0 <= corr <= 1.0:
        raise ValueError("corr must be in [-1, 1]")
    return math.sqrt(
        sd_baseline**2 + sd_final**2 - 2.0 * corr * sd_baseline * sd_final
    )


#: Human-readable provenance for every estimator/equation exposed above.
FORMULA_REFERENCES = {
    "median_iqr_luo": (
        "Luo et al. 2018, Stat Methods Med Res - sample-size weighted mean "
        "+ Wan et al. 2014 quantile-based SD."
    ),
    "median_iqr_wan": "Wan et al. 2014, BMJ - IQR/range SD estimator.",
    "median_iqr_cochrane": "Cochrane Handbook 6.5.2.5 - SD = IQR/1.35.",
    "median_range_hozo": "Hozo et al. 2005, BMC Med Res Methodol.",
    "sd_from_se": "Cochrane Handbook 6.5.2.2 - SD = SE * sqrt(n).",
    "sd_from_ci": "Cochrane Handbook 6.5.2.2 - CI -> SE -> SD.",
    "sd_from_p": "Cochrane Handbook 6.5.2.3 - p/t -> SE -> SD.",
    "combine_groups": "Cochrane Handbook Table 6.5.a - combine subgroups.",
    "change_sd": "Cochrane Handbook 6.5.2.8 - change SD from correlation.",
    "smd": "Cohen 1988; Hedges 1981; Borenstein et al. 2009.",
    "d_from_t": "Campbell Collaboration effect-size equations; Borenstein 2009.",
    "d_from_f": "Campbell Collaboration; one-way ANOVA F = t^2 when df = 1.",
    "ancova": "Campbell Collaboration - ANCOVA error-term recovery.",
    "two_way_anova": "Campbell Collaboration - two-way ANOVA pooled SD.",
    "chi2_to_d": "Campbell Collaboration - chi-square to d.",
    "ols_b": "Campbell Collaboration - OLS treatment-dummy coefficient.",
    "logistic_b": "Campbell Collaboration - logit/Cox/probit conversions.",
    "fisher_z": "Fisher 1921; Borenstein et al. 2009.",
    "ordinal": "Campbell Collaboration - ordinal distribution scoring.",
    "pretest_posttest": "Morris 2008 - pretest/posttest standardized change.",
    "cluster": "What Works Clearinghouse - ICC cluster adjustment.",
    "ratio_of_means": "Cochrane Handbook 6.5.4 - ratio of means.",
    "geometric_mean": "Cochrane Handbook 6.5.4 - log-scale geometric means.",
}


def formula_reference(topic: str) -> str:
    """Return the published source for a named estimator/equation."""
    try:
        return FORMULA_REFERENCES[topic]
    except KeyError:
        raise KeyError(
            f"Unknown formula topic '{topic}'. Known topics: "
            + ", ".join(sorted(FORMULA_REFERENCES))
        ) from None


# ---------------------------------------------------------------------------
# Convenience aliases used by the harmonization layer
# ---------------------------------------------------------------------------


def normalize_continuous_record(
    record: ContinuousData, method: Optional[str] = None
) -> bool:
    """Public entry point used by the merge pipeline."""
    ok = record.normalize_to_mean_sd(method)
    if not ok:
        logger.debug(
            "Could not normalise %s / %s to mean+SD",
            record.group_label,
            record.variable,
        )
    return ok
