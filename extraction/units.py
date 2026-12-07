"""Deterministic unit conversion for clinical and physical quantities.

Two layers, matching the standard architecture:

* **Layer 1 - dimensional**: length, mass, time, pressure, temperature,
  catalytic activity, cell counts and same-basis concentrations.  Conversions
  are linear (``value_out = value_in * scale + offset``) and are resolved from
  an algebraic registry (UCUM-style strings are normalised before lookup).
  If the optional ``ucumvert``/``pint`` stack is installed it is used as a
  fallback for any unit the built-in registry does not know.
* **Layer 2 - molar/equivalence**: mass concentration (mg/dL) <-> molar
  concentration (mmol/L) <-> chemical equivalence (mEq/L) using an
  analyte-specific molecular weight and valence.

Dispersion measures (SD, SE, IQR, CI half-width) must be scaled by
``abs(scale)`` only; ``Conversion.apply_dispersion`` enforces that.  CI bounds
and quartiles are locations and use the full affine transform.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional


class UnitConversionError(ValueError):
    """Raised when two units cannot be converted deterministically."""


@dataclass(frozen=True)
class UnitDef:
    canonical: str
    category: str
    to_base: float
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalyteDef:
    name: str
    molecular_weight: Optional[float] = None  # g/mol
    valence: Optional[int] = None
    loinc: Optional[str] = None
    note: str = ""


# ---------------------------------------------------------------------------
# Analyte registry (molecular weight in g/mol, ionic valence)
# ---------------------------------------------------------------------------

_ANALYTE_ROWS = [
    # name, molecular weight, valence, LOINC, note
    ("glucose", 180.182, None, "2345-7", "blood/CSF/urine glucose"),
    ("cholesterol", 386.7, None, "2093-3", "total cholesterol"),
    ("hdl_cholesterol", 386.7, None, "2085-9", "HDL cholesterol"),
    ("ldl_cholesterol", 386.7, None, "2089-1", "LDL cholesterol"),
    ("vldl_cholesterol", 386.7, None, "13458-5", "VLDL cholesterol"),
    ("triglycerides", 885.7, None, "2571-8", "triolein basis"),
    ("creatinine", 113.12, None, "2160-0", "serum creatinine"),
    ("bilirubin", 584.7, None, "1975-2", "total bilirubin"),
    ("urea", 28.014, None, "3094-0", "BUN; 1 mmol/L = 2.8 mg/dL"),
    ("uric_acid", 168.11, None, "3084-1", "serum uric acid"),
    ("lactate", 90.08, None, "2518-9", "blood lactate"),
    ("calcium", 40.078, 2, "17861-6", "divalent"),
    ("magnesium", 24.305, 2, "2601-3", "divalent"),
    ("phosphorus", 30.974, None, "2777-1", "inorganic phosphate"),
    ("sodium", 22.99, 1, "2951-2", "monovalent"),
    ("potassium", 39.098, 1, "2823-3", "monovalent"),
    ("chloride", 35.45, 1, "2075-0", "monovalent"),
    ("bicarbonate", 61.017, 1, "2028-9", "CO2 / HCO3-"),
    ("iron", 55.845, None, "2498-4", "serum iron"),
    ("cortisol", 362.46, None, "2143-6", "blood cortisol"),
    ("free_t4", 776.87, None, "3024-7", "free thyroxine"),
    ("vitamin_b12", 1355.37, None, "2132-9", "cobalamin"),
    ("hba1c", None, None, "4548-4", "glycated haemoglobin"),
]

ANALYTES: dict[str, AnalyteDef] = {
    name: AnalyteDef(name, mw, valence, loinc, note)
    for name, mw, valence, loinc, note in _ANALYTE_ROWS
}

# mg/dL per mmol/L (= molecular weight / 10). Kept for backwards compatibility.
ANALYTE_FACTORS: dict[str, float] = {
    name: definition.molecular_weight / 10.0
    for name, definition in ANALYTES.items()
    if definition.molecular_weight is not None
}

_ANALYTE_SYNONYMS = {
    "cholesterol_total": "cholesterol",
    "total-cholesterol": "cholesterol",
    "total_cholesterol": "cholesterol",
    "high_density_lipoprotein": "hdl_cholesterol",
    "low_density_lipoprotein": "ldl_cholesterol",
    "very_low_density_lipoprotein": "vldl_cholesterol",
    "hdl": "hdl_cholesterol",
    "ldl": "ldl_cholesterol",
    "vldl": "vldl_cholesterol",
    "triglyceride": "triglycerides",
    "tg": "triglycerides",
    "triacylglycerol": "triglycerides",
    "blood_glucose": "glucose",
    "serum_glucose": "glucose",
    "fasting_glucose": "glucose",
    "fpg": "glucose",
    "bun": "urea",
    "urea_nitrogen": "urea",
    "uric": "uric_acid",
    "urate": "uric_acid",
    "bicarb": "bicarbonate",
    "co2": "bicarbonate",
    "hco3": "bicarbonate",
    "free_thyroxine": "free_t4",
    "ft4": "free_t4",
    "b12": "vitamin_b12",
    "cobalamin": "vitamin_b12",
    "hba1c": "hba1c",
    "a1c": "hba1c",
    "glycated_hemoglobin": "hba1c",
}


def _norm(name: str) -> str:
    """Normalise a unit label for lookup (case/space/micro-sign tolerant)."""
    s = name.strip().lower()
    s = s.replace("\u03bc", "u").replace("\u00b5", "u")  # mu and micro sign
    s = s.replace(" ", "").replace(".", "")
    return s


def normalize_analyte(analyte: Optional[str]) -> Optional[str]:
    if analyte is None:
        return None
    s = analyte.strip().lower().replace(" ", "_").replace("-", "_")
    s = _ANALYTE_SYNONYMS.get(s, s)
    return s if s in ANALYTES else s


def resolve_analyte(analyte: str) -> AnalyteDef:
    key = normalize_analyte(analyte)
    if key not in ANALYTES:
        raise UnitConversionError(
            f"Unknown analyte '{analyte}'. Known analytes: "
            + ", ".join(sorted(ANALYTES))
        )
    return ANALYTES[key]


# ---------------------------------------------------------------------------
# Unit registry
# ---------------------------------------------------------------------------

_UNITS: dict[str, UnitDef] = {}
_ALIAS: dict[str, str] = {}


def _register(
    canonical: str, category: str, to_base: float, aliases: tuple[str, ...] = ()
) -> None:
    unit = UnitDef(canonical, category, to_base, aliases)
    _UNITS[canonical] = unit
    for alias in (canonical, *aliases):
        _ALIAS[_norm(alias)] = canonical


# --- mass concentration: base unit mg/dL -------------------------------
_register("mg/dl", "mass_concentration", 1.0, ("mgdl", "mg/100ml", "mg%"))
_register("mg/l", "mass_concentration", 0.1)
_register("mg/ml", "mass_concentration", 100.0)
_register("g/l", "mass_concentration", 100.0)
_register("g/dl", "mass_concentration", 1000.0)
_register("ug/dl", "mass_concentration", 0.01, ("mcg/dl",))
_register("ug/l", "mass_concentration", 1e-4, ("mcg/l",))
_register("ug/ml", "mass_concentration", 0.1, ("mcg/ml",))
_register("ng/dl", "mass_concentration", 1e-5)
_register("ng/l", "mass_concentration", 1e-7)
_register("ng/ml", "mass_concentration", 1e-4)
_register("pg/ml", "mass_concentration", 1e-7)
_register("pg/dl", "mass_concentration", 1e-8)

# --- substance concentration: base unit mmol/L -------------------------
_register("mmol/l", "substance_concentration", 1.0)
_register("umol/l", "substance_concentration", 1e-3, ("mcmol/l",))
_register("nmol/l", "substance_concentration", 1e-6)
_register("pmol/l", "substance_concentration", 1e-9)
_register("mol/l", "substance_concentration", 1e3)

# --- chemical equivalence: base unit mEq/L -----------------------------
_register("meq/l", "equivalents", 1.0, ("millieq/l",))
_register("eq/l", "equivalents", 1e3)
_register("ueq/l", "equivalents", 1e-3, ("mceq/l",))

# --- catalytic activity: base unit U/L ---------------------------------
_register("u/l", "catalytic_activity", 1.0, ("iu/l", "units/l"))
_register("nkat/l", "catalytic_activity", 0.06)
_register("ukat/l", "catalytic_activity", 60.0, ("mckat/l",))
_register("kat/l", "catalytic_activity", 60000.0)

# --- cell counts: base unit /uL ---------------------------------------
_register("/ul", "count_concentration", 1.0,
          ("/µl", "/microl", "/mm3", "/cmm", "cells/ul", "cells/µl"))
_register("10*3/ul", "count_concentration", 1e3,
          ("10^3/ul", "x10^3/ul", "k/ul", "k/mcl", "thousand/ul"))
_register("10*6/ul", "count_concentration", 1e6,
          ("10^6/ul", "x10^6/ul", "m/ul", "million/ul"))
_register("10*9/l", "count_concentration", 1e3,
          ("10^9/l", "x10^9/l", "giga/l"))
_register("10*12/l", "count_concentration", 1e6,
          ("10^12/l", "x10^12/l", "tera/l"))

# --- pressure: base unit mmHg -----------------------------------------
_register("mmhg", "pressure", 1.0, ("mm[hg]", "torr"))
_register("kpa", "pressure", 7.50061683)
_register("pa", "pressure", 0.00750061683)
_register("mbar", "pressure", 0.750061683)
_register("bar", "pressure", 750.061683)
_register("atm", "pressure", 760.0)
_register("cmh2o", "pressure", 0.735559, ("cm[h2o]",))

# --- temperature (special affine handling) ----------------------------
_register("c", "temperature", 1.0, ("°c", "degc", "celsius"))
_register("f", "temperature", 1.0, ("°f", "degf", "fahrenheit"))
_register("k", "temperature", 1.0, ("kelvin",))

# --- time: base unit day ----------------------------------------------
_register("hour", "time", 1 / 24, ("hours", "h", "hr", "hrs"))
_register("day", "time", 1.0, ("days", "d"))
_register("week", "time", 7.0, ("weeks", "wk", "wks"))
_register("month", "time", 30.4375, ("months", "mo", "mos"))
_register("year", "time", 365.25, ("years", "yr", "yrs", "a"))

# --- length: base unit cm ---------------------------------------------
_register("mm", "length", 0.1)
_register("cm", "length", 1.0)
_register("m", "length", 100.0)
_register("inch", "length", 2.54, ("inches", "in"))
_register("ft", "length", 30.48, ("foot", "feet"))

# --- mass: base unit g ------------------------------------------------
_register("ug", "mass", 1e-6, ("mcg",))
_register("mg", "mass", 1e-3)
_register("g", "mass", 1.0)
_register("kg", "mass", 1e3)
_register("lb", "mass", 453.59237, ("pound", "pounds"))

# --- dimensionless fractions -----------------------------------------
_register("%", "fraction", 0.01, ("percent", "pct"))
_register("1", "fraction", 1.0,
          ("fraction", "ratio", "unitless", "v/v", "l/l", "none"))

# --- HbA1c IFCC -------------------------------------------------------
_register("mmol/mol", "hba1c_ifcc", 1.0, ("ifcc", "mmol_mol"))

_CONCENTRATION_CATEGORIES = {
    "mass_concentration",
    "substance_concentration",
    "equivalents",
}

#: Canonical -> UCUM spelling used by the optional pint backend.
_UCUM_SPELLING = {
    "mg/dl": "mg/dL",
    "mg/l": "mg/L",
    "g/l": "g/L",
    "g/dl": "g/dL",
    "mmol/l": "mmol/L",
    "umol/l": "umol/L",
    "nmol/l": "nmol/L",
    "pmol/l": "pmol/L",
    "meq/l": "meq/L",
    "u/l": "U/L",
    "ukat/l": "ukat/L",
    "kat/l": "kat/L",
    "/ul": "/uL",
    "10*3/ul": "10*3/uL",
    "10*6/ul": "10*6/uL",
    "10*9/l": "10*9/L",
    "mmhg": "mm[Hg]",
    "cmh2o": "cm[H2O]",
    "%": "%",
}


def normalize_ucum(text: str) -> str:
    """Best-effort normalisation of messy clinical unit strings to UCUM-ish form."""
    s = text.strip()
    s = s.replace("\u03bc", "u").replace("\u00b5", "u")
    s = re.sub(r"(?i)\bx?\s*10\s*[\^]?\s*([369])\b", r"10*\1", s)
    s = re.sub(r"(?i)\b[kK]\s*/\s*mc?l\b", "10*3/ul", s)
    s = s.replace("mEq", "meq").replace("MEQ", "meq")
    s = s.replace("Eq", "eq")
    s = re.sub(r"(?i)\bIU\b", "[IU]", s)
    s = re.sub(r"(?i)/\s*HPF\b", "/[HPF]", s)
    s = re.sub(r"(?i)/\s*LPF\b", "/[LPF]", s)
    s = re.sub(r"(?<![A-Za-z])1\.73\s*m2", "{1.73_m2}", s)
    for noise in ("RATIO", "ratio", "pH", "PH", "NONE"):
        s = s.replace(noise, "")
    return s.strip()


def resolve_unit(name: str) -> UnitDef:
    key = _norm(name)
    canonical = _ALIAS.get(key)
    if canonical is None:
        canonical = _ALIAS.get(_norm(normalize_ucum(name)))
    if canonical is None:
        raise UnitConversionError(
            f"Unknown unit '{name}'. Supported units: "
            + ", ".join(sorted(_UNITS))
        )
    return _UNITS[canonical]


@dataclass(frozen=True)
class Conversion:
    """A linear unit conversion, split into level and dispersion behaviour."""

    from_unit: str
    to_unit: str
    scale: float
    offset: float
    category: str
    analyte: Optional[str] = None
    warnings: tuple[str, ...] = ()

    def apply(self, value: float) -> float:
        """Convert a location/level value (mean, median, quartile, bound)."""
        return value * self.scale + self.offset

    def apply_dispersion(self, value: float) -> float:
        """Convert a spread value (SD, SE, CI half-width, IQR)."""
        return abs(self.scale) * value


def _temperature_conversion(fu: UnitDef, tu: UnitDef) -> Conversion:
    def to_celsius(value_at_1: float, value_at_0: float) -> tuple[float, float]:
        # Convert unit -> Celsius as an affine map.
        if fu.canonical == "c":
            return 1.0, 0.0
        if fu.canonical == "f":
            return 5.0 / 9.0, -32.0 * 5.0 / 9.0
        if fu.canonical == "k":
            return 1.0, -273.15
        raise UnitConversionError(f"Unsupported temperature unit '{fu.canonical}'")

    def from_celsius() -> tuple[float, float]:
        if tu.canonical == "c":
            return 1.0, 0.0
        if tu.canonical == "f":
            return 9.0 / 5.0, 32.0
        if tu.canonical == "k":
            return 1.0, 273.15
        raise UnitConversionError(f"Unsupported temperature unit '{tu.canonical}'")

    s1, o1 = to_celsius(1.0, 0.0)
    s2, o2 = from_celsius()
    return Conversion(
        fu.canonical, tu.canonical, s1 * s2, o1 * s2 + o2, "temperature"
    )


def _hba1c_conversion(fu: UnitDef, tu: UnitDef) -> Conversion:
    ngsp_to_ifcc = 10.929

    def to_ngsp() -> tuple[float, float]:
        if fu.canonical == "%":
            return 1.0, 0.0
        if fu.category == "hba1c_ifcc":
            return 1.0 / ngsp_to_ifcc, 2.15
        raise UnitConversionError(
            f"Cannot treat '{fu.canonical}' as HbA1c."
        )

    a, b = to_ngsp()

    if tu.category == "hba1c_ifcc":
        return Conversion(
            fu.canonical, tu.canonical, a * ngsp_to_ifcc,
            b * ngsp_to_ifcc - 2.15 * ngsp_to_ifcc, "hba1c",
        )
    if tu.canonical == "%":
        return Conversion(fu.canonical, tu.canonical, a, b, "hba1c")
    if tu.category == "mass_concentration":
        scale = 28.7 * a / tu.to_base
        offset = (28.7 * b - 46.7) / tu.to_base
        msg = (
            "HbA1c -> estimated average glucose uses the ADAG equation "
            "(an estimate, not a direct measurement conversion)."
        )
        return Conversion(
            fu.canonical, tu.canonical, scale, offset, "hba1c_to_glucose",
            warnings=(msg,),
        )
    if tu.category == "substance_concentration":
        scale = 1.59 * a / tu.to_base
        offset = (1.59 * b - 2.59) / tu.to_base
        msg = (
            "HbA1c -> estimated average glucose uses the ADAG equation "
            "(an estimate, not a direct measurement conversion)."
        )
        return Conversion(
            fu.canonical, tu.canonical, scale, offset, "hba1c_to_glucose",
            warnings=(msg,),
        )
    raise UnitConversionError(
        f"Cannot convert HbA1c to '{tu.canonical}'."
    )


def _molar_conversion(
    fu: UnitDef, tu: UnitDef, analyte: Optional[str]
) -> Conversion:
    definition = ANALYTES.get(analyte) if analyte else None

    needs_mass = (
        fu.category == "mass_concentration"
        or tu.category == "mass_concentration"
    )
    needs_valence = (
        fu.category == "equivalents" or tu.category == "equivalents"
    )
    if needs_mass and (definition is None or definition.molecular_weight is None):
        raise UnitConversionError(
            f"Converting '{fu.canonical}' to '{tu.canonical}' needs a molar "
            "mass. Pass analyte= one of: "
            + ", ".join(sorted(ANALYTE_FACTORS))
        )
    if needs_valence and (definition is None or not definition.valence):
        raise UnitConversionError(
            f"Converting '{fu.canonical}' to '{tu.canonical}' needs an ionic "
            "valence. Pass analyte= one of: "
            + ", ".join(
                sorted(
                    name for name, d in ANALYTES.items() if d.valence
                )
            )
        )

    factor = (
        definition.molecular_weight / 10.0
        if definition and definition.molecular_weight is not None
        else None
    )
    valence = definition.valence if definition else None

    def to_mmol(unit: UnitDef) -> float:
        if unit.category == "mass_concentration":
            return unit.to_base / factor  # type: ignore[operator]
        if unit.category == "substance_concentration":
            return unit.to_base
        return unit.to_base / valence  # type: ignore[operator]

    def from_mmol(unit: UnitDef) -> float:
        if unit.category == "mass_concentration":
            return factor / unit.to_base  # type: ignore[operator]
        if unit.category == "substance_concentration":
            return 1.0 / unit.to_base
        return valence / unit.to_base  # type: ignore[operator]

    scale = to_mmol(fu) * from_mmol(tu)
    warnings: list[str] = []
    if definition:
        warnings.append(
            f"Used analyte '{definition.name}' "
            f"(MW={definition.molecular_weight} g/mol"
            + (f", valence={definition.valence}" if definition.valence else "")
            + ")."
        )
    return Conversion(
        fu.canonical, tu.canonical, scale, 0.0, "molar_concentration",
        definition.name if definition else analyte, warnings=tuple(warnings),
    )


def _pint_conversion(from_unit: str, to_unit: str) -> Optional[Conversion]:
    """Optional UCUM+pint fallback; returns None when unavailable."""
    try:  # pragma: no cover - depends on optional third-party packages
        from ucumvert import PintUcumRegistry
    except Exception:
        return None

    def spell(canonical: str) -> str:
        return _UCUM_SPELLING.get(canonical, canonical)

    try:  # pragma: no cover
        registry = PintUcumRegistry()
        f = spell(from_unit)
        t = spell(to_unit)
        q0 = registry.from_ucum(f"0 {f}")
        q1 = registry.from_ucum(f"1 {f}")
        at0 = q0.to(t).magnitude
        at1 = q1.to(t).magnitude
        return Conversion(
            from_unit, to_unit, at1 - at0, at0, "pint",
            warnings=("Converted via the optional ucumvert/pint backend.",),
        )
    except Exception:
        return None


def conversion(
    from_unit: str, to_unit: str, analyte: Optional[str] = None
) -> Conversion:
    """Return the :class:`Conversion` between two unit labels."""
    fu = resolve_unit(from_unit)
    tu = resolve_unit(to_unit)
    analyte = normalize_analyte(analyte)

    if fu.canonical == tu.canonical:
        return Conversion(fu.canonical, tu.canonical, 1.0, 0.0, fu.category, analyte)

    # HbA1c: IFCC, or NGSP percentage heading to a concentration.
    if (
        fu.category == "hba1c_ifcc"
        or tu.category == "hba1c_ifcc"
        or (
            fu.canonical == "%" and tu.category in _CONCENTRATION_CATEGORIES
        )
        or (
            tu.canonical == "%" and fu.category in _CONCENTRATION_CATEGORIES
        )
    ):
        return _hba1c_conversion(fu, tu)

    if fu.category == "temperature" or tu.category == "temperature":
        if fu.category != "temperature" or tu.category != "temperature":
            raise UnitConversionError(
                f"Cannot convert temperature to '{tu.canonical}'."
            )
        return _temperature_conversion(fu, tu)

    if fu.category == tu.category:
        scale = fu.to_base / tu.to_base
        return Conversion(fu.canonical, tu.canonical, scale, 0.0, fu.category, analyte)

    if (
        fu.category in _CONCENTRATION_CATEGORIES
        and tu.category in _CONCENTRATION_CATEGORIES
    ):
        return _molar_conversion(fu, tu, analyte)

    pint = _pint_conversion(fu.canonical, tu.canonical)
    if pint is not None:
        return pint

    raise UnitConversionError(
        f"No conversion between '{fu.canonical}' ({fu.category}) and "
        f"'{tu.canonical}' ({tu.category})."
    )


def convert_value(
    value: float, from_unit: str, to_unit: str, analyte: Optional[str] = None
) -> float:
    return conversion(from_unit, to_unit, analyte).apply(value)


def convert_dispersion(
    value: float, from_unit: str, to_unit: str, analyte: Optional[str] = None
) -> float:
    return conversion(from_unit, to_unit, analyte).apply_dispersion(value)


def infer_analyte(variable: Optional[str]) -> Optional[str]:
    """Best-effort analyte detection from an outcome label."""
    if not variable:
        return None
    key = variable.lower().replace(" ", "_").replace("-", "_")
    # Check HbA1c first so it is not swallowed by the glucose alias.
    for token in ("hba1c", "a1c", "glycated"):
        if token in key:
            return "hba1c"
    for analyte in sorted(ANALYTES, key=len, reverse=True):
        if analyte in key:
            return analyte
    for token, analyte in sorted(
        _ANALYTE_SYNONYMS.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if token in key:
            return analyte
    return None


def supported_units() -> list[str]:
    return sorted(_UNITS)


def supported_analytes() -> list[str]:
    return sorted(ANALYTES)
