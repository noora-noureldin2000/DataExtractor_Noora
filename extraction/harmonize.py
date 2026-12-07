"""Cross-study harmonization and merge pipeline.

The extraction engine normalises one PDF at a time.  This module turns a set
of per-study ``*_extraction.json`` files into a single, analysis-ready dataset:

1. every continuous outcome is reduced to mean +/- SD (median/IQR,
   median/range, SE, CI, p/t, change-from-baseline ...)
2. every outcome is converted to a common unit when a conversion exists
3. effects are computed within each study (MD or SMD, OR/RR/RD)
4. effects are pooled with inverse-variance weighting and heterogeneity
   statistics (Q, I^2) are reported
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Optional

from extraction import units
from extraction.biostatistics import (
    ContinuousData,
    DichotomousData,
    EffectEstimate,
    combine_groups,
    mean_difference,
    pool_log_effects,
    smd,
    two_by_two,
)
from utils.helpers import logger, save_json


# ---------------------------------------------------------------------------
# Loading and normalising
# ---------------------------------------------------------------------------


def load_results(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Load one or more extraction JSON files (files or directories)."""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob("*_extraction.json")))
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(f"Extraction result not found: {path}")
    if not files:
        raise FileNotFoundError("No extraction JSON files found.")
    loaded = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            loaded.append(json.load(fh))
    return loaded


_CONTINUOUS_FIELDS = {f.name for f in dataclasses.fields(ContinuousData)}


def _continuous_from_dict(arm_label: str, raw: dict[str, Any]) -> ContinuousData:
    data = dict(raw)
    if "min" in data and "min_value" not in data:
        data["min_value"] = data.pop("min")
    if "max" in data and "max_value" not in data:
        data["max_value"] = data.pop("max")
    kwargs = {k: v for k, v in data.items() if k in _CONTINUOUS_FIELDS}
    kwargs["group_label"] = arm_label
    kwargs.setdefault("n", None)
    kwargs["warnings"] = list(raw.get("warnings") or [])
    return ContinuousData(**kwargs)


def _dichotomous_from_dict(
    arm_label: str, raw: dict[str, Any]
) -> DichotomousData:
    return DichotomousData(
        group_label=arm_label,
        events=int(raw.get("events") or 0),
        total=int(raw.get("total") or 0),
        variable=raw.get("variable"),
        source_page=raw.get("source_page"),
        adjusted=raw.get("adjusted"),
    )


def infer_analyte(variable: Optional[str]) -> Optional[str]:
    """Best-effort analyte detection from an outcome label."""
    return units.infer_analyte(variable)


@dataclass
class HarmonizedRecord:
    study_id: str
    arm_label: str
    population: Optional[str]
    variable: str
    n: Optional[int]
    mean: Optional[float]
    sd: Optional[float]
    unit: Optional[str]
    data_type: str
    source_page: Optional[int]
    timepoint: Optional[str] = None
    adjusted: Optional[bool] = None
    converted_from: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _target_unit_for(
    variable: str,
    records: list[HarmonizedRecord],
    target_units: dict[str, str],
) -> Optional[str]:
    if variable in target_units:
        return _canonical_unit(target_units[variable])
    for key, value in target_units.items():
        if key.lower() in variable.lower():
            return _canonical_unit(value)
    present = [r.unit for r in records if r.unit]
    if present:
        return Counter(present).most_common(1)[0][0]
    return None


def normalize_study(
    study: dict[str, Any],
    estimator: Optional[str] = None,
    target_units: Optional[dict[str, str]] = None,
) -> list[HarmonizedRecord]:
    study_id = study.get("study_id", "unknown")
    target_units = target_units or {}
    records: list[HarmonizedRecord] = []

    for arm in study.get("arms", []):
        arm_label = arm.get("label", "Unknown")
        population = arm.get("population")
        for raw in arm.get("continuous", []):
            cd = _continuous_from_dict(arm_label, raw)
            cd.normalize_to_mean_sd(estimator)
            if cd.unit:
                target = _target_unit_for(
                    cd.variable or "", records, target_units
                )
                if target and target != cd.unit:
                    cd.convert_unit(target, infer_analyte(cd.variable))
            records.append(
                HarmonizedRecord(
                    study_id=study_id,
                    arm_label=arm_label,
                    population=population,
                    variable=cd.variable or "unspecified",
                    n=cd.n,
                    mean=cd.mean,
                    sd=cd.sd,
                    unit=_canonical_unit(cd.unit),
                    data_type=cd.data_type,
                    source_page=cd.source_page,
                    timepoint=cd.timepoint,
                    adjusted=cd.adjusted,
                    converted_from=cd.converted_from,
                    warnings=list(cd.warnings) + cd.validate(),
                )
            )
    return records


def _has_explicit_target(variable: str, target_units: dict[str, str]) -> bool:
    if variable in target_units:
        return True
    return any(key.lower() in variable.lower() for key in target_units)


def apply_target_units(
    records: list[HarmonizedRecord], target_units: dict[str, str]
) -> list[str]:
    """Second pass: convert every record now that all units are known."""
    warnings: list[str] = []
    implicit_warned: set[str] = set()
    for record in records:
        record.unit = _canonical_unit(record.unit)
        if not record.unit:
            continue
        target = _target_unit_for(record.variable, records, target_units)
        if not target or target == record.unit:
            continue
        try:
            conv = units.conversion(
                record.unit, target, infer_analyte(record.variable)
            )
        except units.UnitConversionError as exc:
            warnings.append(f"{record.study_id}/{record.variable}: {exc}")
            continue
        if not _has_explicit_target(record.variable, target_units) and (
            record.variable not in implicit_warned
        ):
            warnings.append(
                f"{record.variable}: no explicit --target-unit was given; "
                f"converted to the most common unit '{target}'. Pass "
                "--target-unit to make this choice explicit."
            )
            implicit_warned.add(record.variable)
        if record.mean is not None:
            record.mean = conv.apply(record.mean)
        if record.sd is not None:
            record.sd = conv.apply_dispersion(record.sd)
        record.converted_from = (
            f"{record.unit} -> {conv.to_unit} "
            f"(scale={conv.scale:.6g}, offset={conv.offset:.6g})"
        )
        record.unit = conv.to_unit
        record.warnings.extend(conv.warnings)
    return warnings


# ---------------------------------------------------------------------------
# Within-study effects
# ---------------------------------------------------------------------------


def _canonical_unit(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    try:
        return units.resolve_unit(name).canonical
    except units.UnitConversionError:
        return name


def _pick_reference(
    arms: list[HarmonizedRecord], reference_arm: Optional[str]
) -> Optional[HarmonizedRecord]:
    if reference_arm:
        for arm in arms:
            if reference_arm.lower() in arm.arm_label.lower():
                return arm
    control_tokens = (
        "control", "placebo", "comparator", "sham", "usual care",
        "standard care", "no treatment", "untreated", "reference",
    )
    for arm in arms:
        label = arm.arm_label.lower()
        if any(token in label for token in control_tokens):
            return arm
    return arms[0] if arms else None


def _combine_records(records: list[HarmonizedRecord]) -> Optional[dict[str, float]]:
    valid = [
        r for r in records
        if r.mean is not None and r.sd is not None and r.n and r.n > 0
    ]
    if not valid:
        return None
    return combine_groups(
        [r.mean for r in valid],  # type: ignore[misc]
        [r.sd for r in valid],  # type: ignore[misc]
        [int(r.n) for r in valid],  # type: ignore[arg-type]
    )


def continuous_effects(
    records: list[HarmonizedRecord],
    outcome: str,
    mode: str = "md",
    reference_arm: Optional[str] = None,
    multi_arm: str = "combine",
    level: float = 0.95,
) -> list[dict[str, Any]]:
    """Compute MD or SMD for each study that reports this outcome."""
    mode = (mode or "md").lower()
    if mode not in {"md", "smd"}:
        raise ValueError(f"mode must be 'md' or 'smd', got '{mode}'")
    by_study: dict[str, list[HarmonizedRecord]] = defaultdict(list)
    for record in records:
        if record.variable == outcome:
            by_study[record.study_id].append(record)

    effects: list[dict[str, Any]] = []
    for study_id, study_records in by_study.items():
        usable = [
            r for r in study_records
            if r.mean is not None and r.sd is not None and r.n and r.n > 0
        ]
        if len(usable) < 2:
            effects.append(
                {
                    "study_id": study_id,
                    "outcome": outcome,
                    "effect_type": "single_arm",
                    "warning": "Fewer than two usable arms; effect not computed.",
                }
            )
            continue

        units_used = sorted({_canonical_unit(r.unit) for r in usable if r.unit})
        if mode == "md" and len(units_used) > 1:
            effects.append(
                {
                    "study_id": study_id,
                    "outcome": outcome,
                    "effect_type": "MD",
                    "warning": (
                        "Arms report incompatible units "
                        f"({', '.join(u for u in units_used if u)}); "
                        "use --merge-mode smd instead."
                    ),
                }
            )
            continue

        reference = _pick_reference(usable, reference_arm)
        if reference is None:
            continue
        comparisons = [r for r in usable if r is not reference]
        if multi_arm == "select" and len(comparisons) > 1:
            comparisons = comparisons[:1]
        elif multi_arm == "combine" and len(comparisons) > 1:
            combined = _combine_records(comparisons)
            if combined is None:
                continue
            # Represent the pooled comparison as a synthetic record.
            comparisons = [
                HarmonizedRecord(
                    study_id=study_id,
                    arm_label="combined_comparisons",
                    population=None,
                    variable=outcome,
                    n=int(combined["n"]),
                    mean=combined["mean"],
                    sd=combined["sd"],
                    unit=comparisons[0].unit,
                    data_type=comparisons[0].data_type,
                    source_page=None,
                )
            ]

        for comparison in comparisons:
            try:
                n1 = int(comparison.n)  # type: ignore[arg-type]
                n0 = int(reference.n)  # type: ignore[arg-type]
                non_independent = multi_arm == "all" and len(comparisons) > 1
                if mode == "smd":
                    est = smd(
                        comparison.mean, comparison.sd, n1,  # type: ignore[arg-type]
                        reference.mean, reference.sd, n0,  # type: ignore[arg-type]
                        level=level,
                    )
                    smd_warning = "Hedges' g; different instruments allowed."
                    if non_independent:
                        smd_warning += (
                            " Comparisons share one control group "
                            "(non-independent; use --multi-arm combine)."
                        )
                    effects.append(
                        {
                            "study_id": study_id,
                            "outcome": outcome,
                            "effect_type": "SMD",
                            "comparison": comparison.arm_label,
                            "reference": reference.arm_label,
                            "n1": n1,
                            "n2": n0,
                            "estimate": est["g"],
                            "se": est["se"],
                            "ci_lower": est["ci_lower"],
                            "ci_upper": est["ci_upper"],
                            "unit": None,
                            "warning": smd_warning,
                        }
                    )
                else:
                    est = mean_difference(
                        comparison.mean, comparison.sd, n1,  # type: ignore[arg-type]
                        reference.mean, reference.sd, n0,  # type: ignore[arg-type]
                        level=level,
                    )
                    effects.append(
                        {
                            "study_id": study_id,
                            "outcome": outcome,
                            "effect_type": "MD",
                            "comparison": comparison.arm_label,
                            "reference": reference.arm_label,
                            "n1": n1,
                            "n2": n0,
                            "estimate": est["estimate"],
                            "se": est["se"],
                            "ci_lower": est["ci_lower"],
                            "ci_upper": est["ci_upper"],
                            "unit": comparison.unit,
                            "warning": (
                                "Comparisons share one control group "
                                "(non-independent; use --multi-arm combine)."
                                if non_independent else None
                            ),
                        }
                    )
            except (ValueError, TypeError) as exc:
                effects.append(
                    {
                        "study_id": study_id,
                        "outcome": outcome,
                        "effect_type": mode.upper(),
                        "warning": f"Effect not computed: {exc}",
                    }
                )
    return effects


def recovered_effects(
    studies: list[dict[str, Any]],
    outcome: str,
    level: float = 0.95,
) -> list[dict[str, Any]]:
    """Recover SMDs from t/F/chi-square/regression/ordinal reports."""
    z = 1.959963984540054
    rows: list[dict[str, Any]] = []
    for study in studies:
        study_id = study.get("study_id", "unknown")
        seen: set[tuple[Any, ...]] = set()
        for arm in study.get("arms", []):
            for raw in arm.get("continuous", []):
                if (raw.get("variable") or "").strip().lower() != outcome.strip().lower():
                    continue
                dedupe_key = (
                    study_id,
                    raw.get("t_statistic"),
                    raw.get("f_statistic"),
                    raw.get("chi2"),
                    raw.get("regression_b"),
                    raw.get("n"),
                    raw.get("n2"),
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                record = _continuous_from_dict(
                    arm.get("label", "Unknown"), raw
                )
                recovered = record.recover_standardized_effect()
                if not recovered:
                    continue
                estimate = recovered.get("g", recovered.get("d"))
                if estimate is None:
                    continue
                estimate = float(estimate)
                se = recovered.get("se")
                row: dict[str, Any] = {
                    "study_id": study_id,
                    "outcome": outcome,
                    "effect_type": "SMD",
                    "comparison": record.group_label,
                    "estimate": estimate,
                    "se": se,
                    "log_estimate": None,
                    "log_se": None,
                    "method": recovered.get("method"),
                    "warning": (
                        f"Recovered via {recovered.get('method')}; direction "
                        "assumes the reported group order."
                    ),
                }
                if se is not None:
                    row["ci_lower"] = estimate - z * float(se)
                    row["ci_upper"] = estimate + z * float(se)
                rows.append(row)
    return rows


def dichotomous_effects(
    studies: list[dict[str, Any]],
    outcome: str,
    measure: str = "or",
    reference_arm: Optional[str] = None,
    level: float = 0.95,
) -> list[dict[str, Any]]:
    """Compute OR/RR/RD from event counts for each study."""
    effects: list[dict[str, Any]] = []
    for study in studies:
        study_id = study.get("study_id", "unknown")
        arms = []
        for arm in study.get("arms", []):
            for raw in arm.get("dichotomous", []):
                dd = _dichotomous_from_dict(arm.get("label", "Unknown"), raw)
                if (dd.variable or "").strip().lower() == outcome.strip().lower():
                    arms.append(dd)
        if len(arms) < 2:
            continue
        reference = None
        if reference_arm:
            for arm in arms:
                if reference_arm.lower() in arm.group_label.lower():
                    reference = arm
                    break
        reference = reference or arms[0]
        comparisons = [a for a in arms if a is not reference]
        if len(comparisons) > 1:
            # Pool event counts across comparison arms to keep independence.
            ev = sum(a.events for a in comparisons)
            tot = sum(a.total for a in comparisons)
            comparisons = [
                DichotomousData(
                    group_label="combined_comparisons",
                    events=ev,
                    total=tot,
                    variable=outcome,
                )
            ]
        for comparison in comparisons:
            try:
                table = two_by_two(
                    comparison.events, comparison.total,
                    reference.events, reference.total,
                    level=level,
                )
            except ValueError as exc:
                effects.append(
                    {
                        "study_id": study_id,
                        "outcome": outcome,
                        "effect_type": measure.upper(),
                        "warning": f"Effect not computed: {exc}",
                    }
                )
                continue
            chosen: EffectEstimate = table[measure]  # type: ignore[index]
            effects.append(
                {
                    "study_id": study_id,
                    "outcome": outcome,
                    "effect_type": chosen.measure,
                    "comparison": comparison.group_label,
                    "reference": reference.group_label,
                    "estimate": chosen.estimate,
                    "se": chosen.se,
                    "log_estimate": chosen.log_estimate,
                    "log_se": chosen.log_se,
                    "ci_lower": chosen.ci_lower,
                    "ci_upper": chosen.ci_upper,
                    "p_value": chosen.p_value,
                    "warning": "; ".join(chosen.warnings) or None,
                }
            )
    return effects


# ---------------------------------------------------------------------------
# Pooling and heterogeneity
# ---------------------------------------------------------------------------


def pool_effects(
    effects: list[dict[str, Any]], log_scale: bool = False
) -> Optional[dict[str, float]]:
    """Fixed-effect inverse-variance pooling with Q and I^2."""
    usable = [
        e for e in effects
        if e.get("estimate") is not None
        and e.get("se") not in (None, 0)
        and (not log_scale or e.get("log_estimate") is not None)
    ]
    if len(usable) < 2:
        return None
    values = [
        e["log_estimate"] if log_scale else e["estimate"] for e in usable
    ]
    ses = [
        e["log_se"] if log_scale else e["se"] for e in usable
    ]
    pooled = pool_log_effects(values, ses)
    weights = pooled["weights"]
    q = sum(w * (v - pooled["estimate"]) ** 2 for w, v in zip(weights, values))
    df = len(values) - 1
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0
    z = pooled["estimate"] / pooled["se"] if pooled["se"] > 0 else 0.0
    normal = NormalDist()
    p_value = 2 * (1 - normal.cdf(abs(z)))
    result = {
        "k": len(values),
        "estimate": pooled["estimate"],
        "se": pooled["se"],
        "ci_lower": pooled["estimate"] - 1.959963984540054 * pooled["se"],
        "ci_upper": pooled["estimate"] + 1.959963984540054 * pooled["se"],
        "z": z,
        "p_value": p_value,
        "q": q,
        "df": df,
        "i2_percent": i2,
    }
    if log_scale:
        result.update(
            {
                "estimate": math.exp(pooled["estimate"]),
                "ci_lower": math.exp(
                    pooled["estimate"] - 1.959963984540054 * pooled["se"]
                ),
                "ci_upper": math.exp(
                    pooled["estimate"] + 1.959963984540054 * pooled["se"]
                ),
            }
        )
    return result


# ---------------------------------------------------------------------------
# Top-level merge
# ---------------------------------------------------------------------------


def merge_studies(
    paths: Iterable[str | Path],
    target_units: Optional[dict[str, str]] = None,
    estimator: Optional[str] = None,
    mode: str = "md",
    binary_measure: str = "or",
    reference_arm: Optional[str] = None,
    multi_arm: str = "combine",
) -> dict[str, Any]:
    """Load, harmonize and pool a collection of extraction results."""
    studies = load_results(paths)
    target_units = target_units or {}

    records: list[HarmonizedRecord] = []
    for study in studies:
        records.extend(normalize_study(study, estimator, target_units))
    unit_warnings = apply_target_units(records, target_units)

    outcomes = {r.variable for r in records}
    for study in studies:
        for arm in study.get("arms", []):
            for raw in arm.get("dichotomous", []):
                variable = (raw.get("variable") or "").strip()
                if variable:
                    outcomes.add(variable)
    outcomes = sorted(outcomes)
    result: dict[str, Any] = {
        "studies": len(studies),
        "records": [r.as_dict() for r in records],
        "outcomes": {},
        "warnings": unit_warnings,
    }

    for outcome in outcomes:
        outcome_records = [r for r in records if r.variable == outcome]
        adjusted_flags = {
            r.adjusted for r in outcome_records if r.adjusted is not None
        }
        if len(adjusted_flags) > 1:
            result["warnings"].append(
                f"{outcome}: mixes adjusted and crude estimates; the adjusted "
                "effects should be preferred for pooling."
            )
        elif adjusted_flags == {False}:
            result["warnings"].append(
                f"{outcome}: only crude/unadjusted estimates were captured; "
                "check the narrative for a confounder-adjusted effect."
            )
        timepoints = sorted(
            {r.timepoint for r in outcome_records if r.timepoint}
        )
        if len(timepoints) > 1:
            result["warnings"].append(
                f"{outcome}: multiple follow-up time points are present "
                f"({', '.join(timepoints)}); analyze each time point separately."
            )
        units_present = sorted(
            {r.unit for r in outcome_records if r.unit}
        )
        effective_mode = mode
        if mode == "auto":
            effective_mode = "md" if len(units_present) <= 1 else "smd"
        effects = continuous_effects(
            records,
            outcome,
            mode=effective_mode,
            reference_arm=reference_arm,
            multi_arm=multi_arm,
        )
        pooled = None
        if effective_mode == "md" and len(units_present) > 1:
            result["warnings"].append(
                f"{outcome}: mixed units {units_present}; pooled mean "
                "difference skipped. Provide --target-unit or use --merge-mode smd."
            )
        else:
            pooled = pool_effects(effects)
        binary = dichotomous_effects(
            studies, outcome, measure=binary_measure,
            reference_arm=reference_arm,
        )
        binary_pooled = (
            pool_effects(binary, log_scale=binary_measure in {"or", "rr"})
            if binary else None
        )
        recovered = recovered_effects(studies, outcome)
        recovered_pooled = (
            pool_effects(recovered) if effective_mode == "smd" else None
        )
        result["outcomes"][outcome] = {
            "units": sorted({r.unit for r in outcome_records if r.unit}),
            "effect_mode": effective_mode,
            "n_records": len(outcome_records),
            "continuous_effects": effects,
            "pooled_continuous": pooled,
            "binary_effects": binary,
            "pooled_binary": binary_pooled,
            "recovered_effects": recovered,
            "pooled_recovered": recovered_pooled,
        }

    if not outcomes:
        result["warnings"].append("No continuous outcomes found to harmonize.")
    return result


def export_merged(
    merged: dict[str, Any], output_dir: str | Path, stem: str = "merged"
) -> tuple[Path, Path]:
    """Write long-format records and per-study effects as CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / f"{stem}_harmonized.csv"
    effects_path = out_dir / f"{stem}_effects.csv"

    records = merged.get("records", [])
    if records:
        with open(records_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    rows: list[dict[str, Any]] = []
    for outcome, payload in merged.get("outcomes", {}).items():
        for effect in payload.get("continuous_effects", []):
            rows.append({"outcome": outcome, **effect})
        for effect in payload.get("binary_effects", []):
            rows.append({"outcome": outcome, **effect})
        for effect in payload.get("recovered_effects", []):
            rows.append({"outcome": outcome, **effect})
        pooled = payload.get("pooled_continuous")
        if pooled:
            rows.append(
                {
                    "outcome": outcome,
                    "study_id": "POOLED",
                    "effect_type": "pooled_continuous",
                    "estimate": pooled["estimate"],
                    "se": pooled["se"],
                    "ci_lower": pooled["ci_lower"],
                    "ci_upper": pooled["ci_upper"],
                    "p_value": pooled["p_value"],
                    "i2_percent": pooled["i2_percent"],
                    "k": pooled["k"],
                }
            )
        pooled_binary = payload.get("pooled_binary")
        if pooled_binary:
            rows.append(
                {
                    "outcome": outcome,
                    "study_id": "POOLED",
                    "effect_type": "pooled_binary",
                    "estimate": pooled_binary["estimate"],
                    "se": pooled_binary["se"],
                    "ci_lower": pooled_binary["ci_lower"],
                    "ci_upper": pooled_binary["ci_upper"],
                    "p_value": pooled_binary["p_value"],
                    "i2_percent": pooled_binary["i2_percent"],
                    "k": pooled_binary["k"],
                }
            )
        pooled_recovered = payload.get("pooled_recovered")
        if pooled_recovered:
            rows.append(
                {
                    "outcome": outcome,
                    "study_id": "POOLED",
                    "effect_type": "pooled_recovered_smd",
                    "estimate": pooled_recovered["estimate"],
                    "se": pooled_recovered["se"],
                    "ci_lower": pooled_recovered["ci_lower"],
                    "ci_upper": pooled_recovered["ci_upper"],
                    "p_value": pooled_recovered["p_value"],
                    "i2_percent": pooled_recovered["i2_percent"],
                    "k": pooled_recovered["k"],
                }
            )
    if rows:
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(effects_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    json_path = out_dir / f"{stem}_merged.json"
    save_json(merged, json_path)
    logger.info(f"Harmonized records: {records_path}")
    logger.info(f"Effects: {effects_path}")
    logger.info(f"Merged JSON: {json_path}")
    return records_path, effects_path


def parse_target_units(pairs: Iterable[str]) -> dict[str, str]:
    """Parse ``outcome=unit`` CLI pairs into a mapping."""
    mapping: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(
                f"Expected OUTCOME=UNIT, got '{pair}' (e.g. glucose=mg/dL)"
            )
        outcome, unit = pair.split("=", 1)
        mapping[outcome.strip()] = unit.strip()
    return mapping
