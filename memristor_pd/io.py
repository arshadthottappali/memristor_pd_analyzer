"""Measurement parsing, schema detection, and data-quality validation.

Raw measurement content is never modified. Numeric pulse rows retain their source-line
positions, including malformed measurements, so fixed-length segmentation cannot shift
silently when a value is missing.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Mapping

import numpy as np
import pandas as pd


ROLE_LABELS = {
    "pulse_number": "Pulse number",
    "voltage": "Read voltage",
    "current": "Current",
    "resistance": "Resistance (optional)",
}


@dataclass
class ParsedMeasurement:
    """Text-level representation of an uploaded measurement file."""

    filename: str
    delimiter: str
    encoding: str
    header_line: int
    columns: list[str]
    units: dict[str, str]
    table: pd.DataFrame
    detected_columns: dict[str, str | None]
    raw_bytes: bytes = field(repr=False)
    sha256: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class PreparedMeasurement:
    """Standardized numeric measurement data and its quality-control record."""

    filename: str
    raw_bytes: bytes = field(repr=False)
    sha256: str = ""
    encoding: str = ""
    delimiter: str = ""
    header_line: int = 1
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    mapping: dict[str, str | None] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    read_voltage_V: float | None = None
    conductance_source: str = ""
    resistance_scale_to_ohm: float | None = None
    qc: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _read_bytes(source: str | Path | bytes | bytearray | BinaryIO) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        return path.read_bytes(), path.name
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "uploaded_measurement.dat"
    filename = Path(getattr(source, "name", "uploaded_measurement.dat")).name
    if hasattr(source, "getvalue"):
        return source.getvalue(), filename
    content = source.read()
    if isinstance(content, str):
        content = content.encode("utf-8")
    return content, filename


def _decode(content: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("The measurement file could not be decoded as text.")


def _detect_delimiter(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()][:30]
    if not lines:
        raise ValueError("The measurement file is empty.")
    candidates = ["\t", ",", ";"]
    scores: dict[str, tuple[int, float]] = {}
    for delimiter in candidates:
        counts = np.array([line.count(delimiter) for line in lines], dtype=float)
        positive = counts[counts > 0]
        if positive.size:
            scores[delimiter] = (int(np.median(positive)), -float(np.std(positive)))
    if scores:
        best = max(scores, key=lambda item: scores[item])
        if scores[best][0] > 0:
            return best
    return "whitespace"


def _normalise(value: object) -> str:
    text = str(value).strip().lower().replace("µ", "u").replace("Ω", "ohm")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _unique_headers(row: list[str], width: int) -> list[str]:
    headers: list[str] = []
    used: dict[str, int] = {}
    for index in range(width):
        base = row[index].strip() if index < len(row) and row[index].strip() else f"column_{index + 1}"
        count = used.get(base, 0)
        used[base] = count + 1
        headers.append(base if count == 0 else f"{base}_{count + 1}")
    return headers


def _header_score(row: list[str]) -> int:
    values = [_normalise(value) for value in row]
    joined = " ".join(values)
    score = 0
    score += 5 if "pulse_number" in joined or "pulse_index" in joined else 0
    score += 2 if any(value == "pulse" for value in values) else 0
    score += 3 if "current" in joined else 0
    score += 3 if "resistance" in joined else 0
    score += 3 if "voltage" in joined else 0
    return score


def _looks_like_units(row: list[str]) -> bool:
    tokens = {_normalise(value) for value in row if str(value).strip()}
    known = {
        "n", "v", "volt", "volts", "mv", "uv", "kv",
        "a", "amp", "amps", "ampere", "ma", "ua", "na", "pa",
        "ohm", "kohm", "mohm", "s", "us", "ms",
    }
    numeric = sum(pd.to_numeric(pd.Series(list(tokens)), errors="coerce").notna()) if tokens else 0
    return bool(tokens & known) and numeric == 0


def _role_score(column: str, unit: str, role: str) -> int:
    name = _normalise(column)
    unit_name = _normalise(unit)
    if role == "pulse_number":
        return (
            100 if name in {"pulse_number", "pulse_no", "pulse_index", "index"}
            else 80 if "pulse" in name and any(word in name for word in ("number", "num", "no", "index"))
            else 20 if name in {"n", "number"}
            else 0
        )
    if role == "current":
        return 100 if "current" in name else 70 if name in {"i", "current_a"} else 40 if unit_name in {"a", "amp", "amps", "ampere", "ma", "ua", "na", "pa"} else 0
    if role == "resistance":
        return 100 if "resistance" in name else 70 if name in {"r", "resistor"} else 40 if "ohm" in unit_name else 0
    if role == "voltage":
        if name in {"pulse_number", "pulse_no", "pulse_index"}:
            return 0
        return 100 if "voltage" in name or name in {"v", "read_voltage"} else 70 if name == "pulse" and unit_name in {"v", "volt", "volts", "mv", "uv", "kv"} else 40 if unit_name in {"v", "volt", "volts", "mv", "uv", "kv"} else 0
    return 0


def detect_columns(columns: list[str], units: Mapping[str, str]) -> dict[str, str | None]:
    """Return the most likely source column for each scientific role."""

    detected: dict[str, str | None] = {}
    already_used: set[str] = set()
    for role in ("pulse_number", "current", "resistance", "voltage"):
        ranked = sorted(
            (( _role_score(column, units.get(column, ""), role), column) for column in columns),
            reverse=True,
        )
        score, selected = ranked[0] if ranked else (0, "")
        if score <= 0 or selected in already_used:
            detected[role] = None
        else:
            detected[role] = selected
            already_used.add(selected)
    return detected


def parse_measurement(source: str | Path | bytes | bytearray | BinaryIO) -> ParsedMeasurement:
    """Parse a delimited measurement file without dropping any post-header rows."""

    content, filename = _read_bytes(source)
    text, encoding = _decode(content)
    delimiter = _detect_delimiter(text)
    if delimiter == "whitespace":
        rows = [re.split(r"\s+", line.strip()) for line in text.splitlines() if line.strip()]
    else:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not rows:
        raise ValueError("The measurement file contains no readable rows.")

    header_scores = [_header_score(row) for row in rows[:30]]
    header_index = int(np.argmax(header_scores))
    warnings: list[str] = []
    if header_scores[header_index] == 0:
        header_index = 0
        warnings.append("No named measurement header was recognized; the first row was used as the header.")

    width = max(len(row) for row in rows[header_index:])
    columns = _unique_headers(rows[header_index], width)
    units = {column: "" for column in columns}
    first_data_index = header_index + 1
    if first_data_index < len(rows) and _looks_like_units(rows[first_data_index]):
        unit_row = rows[first_data_index]
        units = {column: unit_row[index].strip() if index < len(unit_row) else "" for index, column in enumerate(columns)}
        first_data_index += 1

    records: list[list[str]] = []
    source_lines: list[int] = []
    for row_index, row in enumerate(rows[first_data_index:], start=first_data_index + 1):
        padded = list(row[:width]) + [""] * max(0, width - len(row))
        records.append(padded)
        source_lines.append(row_index)
    table = pd.DataFrame(records, columns=columns)
    table.insert(0, "_source_line", source_lines)
    detected = detect_columns(columns, units)
    if detected["pulse_number"] is None:
        warnings.append("No pulse-number column was detected; row order will need to be confirmed manually.")
    if detected["current"] is None and detected["resistance"] is None:
        warnings.append("Neither a current nor resistance column was detected.")
    if encoding not in {"utf-8", "utf-8-sig"}:
        warnings.append(f"File text was decoded using {encoding}.")

    return ParsedMeasurement(
        filename=filename,
        delimiter="tab" if delimiter == "\t" else delimiter,
        encoding=encoding,
        header_line=header_index + 1,
        columns=columns,
        units=units,
        table=table,
        detected_columns=detected,
        raw_bytes=content,
        sha256=hashlib.sha256(content).hexdigest(),
        warnings=warnings,
    )


def _electrical_scale(unit: str, role: str) -> tuple[float, bool]:
    """Return the SI multiplier for common current and voltage unit labels."""

    token = str(unit).strip().lower().replace("µ", "u").replace("μ", "u").replace(" ", "")
    if not token:
        return 1.0, False
    scales = {
        "voltage": {"v": 1.0, "volt": 1.0, "volts": 1.0, "mv": 1e-3, "uv": 1e-6, "kv": 1e3},
        "current": {
            "a": 1.0, "amp": 1.0, "amps": 1.0, "ampere": 1.0,
            "ma": 1e-3, "ua": 1e-6, "na": 1e-9, "pa": 1e-12,
        },
    }
    role_scales = scales[role]
    return (role_scales[token], True) if token in role_scales else (1.0, False)


def auto_read_voltage(parsed: ParsedMeasurement, voltage_column: str | None) -> float | None:
    if not voltage_column:
        return None
    scale, _ = _electrical_scale(parsed.units.get(voltage_column, ""), "voltage")
    values = pd.to_numeric(parsed.table[voltage_column], errors="coerce") * scale
    values = values[np.isfinite(values) & (values != 0)]
    return float(values.median()) if len(values) else None


def _unit_scale(unit: str) -> float | None:
    normalised = _normalise(unit)
    if "mohm" in normalised or "megaohm" in normalised:
        return 1e6
    if "kohm" in normalised or "kiloohm" in normalised:
        return 1e3
    if "ohm" in normalised:
        return 1.0
    return None


def _infer_resistance_scale(
    resistance: np.ndarray,
    current: np.ndarray | None,
    voltage: np.ndarray | None,
    declared_unit: str,
) -> tuple[float | None, str | None]:
    declared = _unit_scale(declared_unit)
    if current is None or voltage is None:
        return declared, None
    valid = (
        np.isfinite(resistance) & np.isfinite(current) & np.isfinite(voltage)
        & (resistance > 0) & (current != 0) & (voltage != 0)
    )
    if valid.sum() < 3:
        return declared, None
    expected = np.abs(voltage[valid] / current[valid])
    candidates = np.array([1.0, 1e3, 1e6])
    errors = [np.median(np.abs(np.log10(resistance[valid] * scale / expected))) for scale in candidates]
    inferred = float(candidates[int(np.argmin(errors))])
    warning = None
    if declared is not None and inferred != declared:
        warning = (
            f"Resistance values are most consistent with a scale of {inferred:g} ohm per reported unit, "
            f"not the declared unit scale of {declared:g}."
        )
    return inferred, warning


def prepare_measurement(
    parsed: ParsedMeasurement,
    mapping: Mapping[str, str | None] | None = None,
    read_voltage_V: float | None = None,
    voltage_unit: str = "auto",
    current_unit: str = "auto",
    resistance_unit: str = "auto",
) -> PreparedMeasurement:
    """Standardize numeric rows and calculate conductance with explicit QC.

    Current/voltage is the primary conductance source. Resistance is used as a
    cross-check when present and becomes the source only when current is absent.
    """

    selected = dict(parsed.detected_columns)
    if mapping:
        selected.update(mapping)
    warnings = list(parsed.warnings)
    pulse_col = selected.get("pulse_number")
    current_col = selected.get("current")
    voltage_col = selected.get("voltage")
    resistance_col = selected.get("resistance")
    if current_col is None and resistance_col is None:
        raise ValueError("Select a current or resistance column before analysis.")

    source = parsed.table.copy()
    measurement_columns = [column for column in (voltage_col, current_col, resistance_col) if column]
    measurement_like = pd.Series(False, index=source.index)
    for column in measurement_columns:
        measurement_like |= pd.to_numeric(source[column], errors="coerce").notna()
    if pulse_col:
        raw_pulse_number = pd.to_numeric(source[pulse_col], errors="coerce")
        measurement_like |= raw_pulse_number.notna()
    excluded_nondata = int((~measurement_like).sum())
    source = source.loc[measurement_like].copy()

    if pulse_col:
        pulse_number = pd.to_numeric(source[pulse_col], errors="coerce").astype(float)
        invalid_pulse_number = pulse_number.isna().to_numpy()
    else:
        pulse_number = pd.Series(np.arange(1, len(source) + 1, dtype=float), index=source.index)
        invalid_pulse_number = np.zeros(len(source), dtype=bool)
        warnings.append("Pulse numbers were generated from row order because no pulse-number column was selected.")

    voltage_unit_label = parsed.units.get(voltage_col or "", "") if voltage_unit == "auto" else voltage_unit
    current_unit_label = parsed.units.get(current_col or "", "") if current_unit == "auto" else current_unit
    voltage_scale, voltage_unit_known = _electrical_scale(voltage_unit_label, "voltage")
    current_scale, current_unit_known = _electrical_scale(current_unit_label, "current")
    if voltage_col and voltage_unit_label and not voltage_unit_known:
        raise ValueError(f"Unsupported voltage unit: {voltage_unit_label!r}.")
    if current_col and current_unit_label and not current_unit_known:
        raise ValueError(f"Unsupported current unit: {current_unit_label!r}.")
    if voltage_col and not voltage_unit_label:
        warnings.append("No voltage unit was declared; values were assumed to be volts and require confirmation.")
    if current_col and not current_unit_label:
        warnings.append("No current unit was declared; values were assumed to be amperes. Confirm this before interpretation.")

    measured_voltage = (
        pd.to_numeric(source[voltage_col], errors="coerce").to_numpy(dtype=float) * voltage_scale
        if voltage_col else np.full(len(source), np.nan)
    )
    current = (
        pd.to_numeric(source[current_col], errors="coerce").to_numpy(dtype=float) * current_scale
        if current_col else None
    )
    resistance = (
        pd.to_numeric(source[resistance_col], errors="coerce").to_numpy(dtype=float)
        if resistance_col else None
    )

    confirmed_voltage = read_voltage_V
    if confirmed_voltage is None and voltage_col:
        finite_voltage = measured_voltage[np.isfinite(measured_voltage) & (measured_voltage != 0)]
        confirmed_voltage = float(np.median(finite_voltage)) if finite_voltage.size else None

    resistance_scale: float | None = None
    resistance_ohm = np.full(len(source), np.nan)
    if resistance is not None:
        if resistance_unit == "auto":
            voltage_for_check = (
                np.full(len(source), confirmed_voltage, dtype=float)
                if confirmed_voltage is not None else measured_voltage
            )
            resistance_scale, unit_warning = _infer_resistance_scale(
                resistance,
                current,
                voltage_for_check,
                parsed.units.get(resistance_col or "", ""),
            )
            if unit_warning:
                warnings.append(unit_warning)
        else:
            scales = {"ohm": 1.0, "kohm": 1e3, "mohm": 1e6}
            resistance_scale = scales.get(_normalise(resistance_unit))
        if resistance_scale is not None:
            resistance_ohm = resistance * resistance_scale

    if current is not None:
        if confirmed_voltage is None or not np.isfinite(confirmed_voltage) or confirmed_voltage == 0:
            raise ValueError("A finite nonzero read voltage is required when conductance is calculated from current.")
        conductance_uS = current / confirmed_voltage * 1e6
        conductance_source = "current / confirmed read voltage"
    else:
        if resistance_scale is None:
            raise ValueError("Confirm the resistance unit before calculating conductance from resistance.")
        conductance_uS = np.divide(
            1e6,
            resistance_ohm,
            out=np.full(len(source), np.nan),
            where=np.isfinite(resistance_ohm) & (resistance_ohm != 0),
        )
        conductance_source = "inverse resistance"

    pulse_array = pulse_number.to_numpy(dtype=float)
    issues: list[str] = []
    row_valid = np.isfinite(conductance_uS) & ~invalid_pulse_number
    if current is not None:
        row_valid &= np.isfinite(current)
    if voltage_col:
        row_valid &= np.isfinite(measured_voltage)
    for index in range(len(source)):
        row_issues: list[str] = []
        if invalid_pulse_number[index]:
            row_issues.append("missing or invalid pulse number")
        if not np.isfinite(conductance_uS[index]):
            row_issues.append("missing or invalid conductance source")
        if voltage_col and not np.isfinite(measured_voltage[index]):
            row_issues.append("missing or invalid measured voltage")
        if current is not None and not np.isfinite(current[index]):
            row_issues.append("missing or invalid current")
        if resistance is not None and not np.isfinite(resistance[index]):
            row_issues.append("missing or invalid resistance")
        issues.append("; ".join(row_issues))

    standardized = pd.DataFrame({
        "source_line": source["_source_line"].to_numpy(dtype=int),
        "pulse_number": pulse_array,
        "measured_voltage_V": measured_voltage,
        "current_A": current if current is not None else np.full(len(source), np.nan),
        "resistance_reported": resistance if resistance is not None else np.full(len(source), np.nan),
        "resistance_ohm": resistance_ohm,
        "conductance_uS": conductance_uS,
        "valid_measurement": row_valid,
        "issue": issues,
    })

    diffs = np.diff(pulse_array)
    finite_transitions = np.isfinite(diffs)
    gaps = np.where(finite_transitions & (diffs > 1))[0]
    duplicates = np.where(finite_transitions & (diffs == 0))[0]
    reversals = np.where(finite_transitions & (diffs < 0))[0]
    finite_pulses = pulse_array[np.isfinite(pulse_array)]
    finite_g = conductance_uS[np.isfinite(conductance_uS)]
    if finite_g.size == 0:
        raise ValueError("No valid conductance values could be calculated from the selected columns and units.")
    voltage_deviation = None
    if confirmed_voltage is not None and voltage_col:
        valid_v = np.isfinite(measured_voltage)
        if valid_v.any():
            voltage_deviation = float(np.max(np.abs(measured_voltage[valid_v] - confirmed_voltage)))
    resistance_ratio = None
    if current is not None and resistance_scale is not None and confirmed_voltage is not None:
        expected_r = np.divide(
            confirmed_voltage,
            current,
            out=np.full(len(source), np.nan),
            where=np.isfinite(current) & (current != 0),
        )
        valid_r = np.isfinite(expected_r) & np.isfinite(resistance_ohm) & (expected_r != 0)
        if valid_r.any():
            resistance_ratio = float(np.median(resistance_ohm[valid_r] / expected_r[valid_r]))

    payload_columns = ["measured_voltage_V", "current_A", "resistance_reported"]
    duplicate_payloads = int(standardized[payload_columns].eq(standardized[payload_columns].shift()).all(axis=1).sum())
    qc: dict[str, object] = {
        "measurement_rows_retained": int(len(standardized)),
        "numeric_pulse_rows": int(np.isfinite(pulse_array).sum()),
        "invalid_pulse_numbers": int(invalid_pulse_number.sum()),
        "nondata_rows_after_header": excluded_nondata,
        "valid_measurements": int(row_valid.sum()),
        "invalid_measurements": int((~row_valid).sum()),
        "pulse_sequence_strictly_consecutive": bool(np.all(np.isfinite(diffs) & (diffs == 1))) if len(diffs) else True,
        "pulse_gaps": int(len(gaps)),
        "duplicate_pulse_numbers": int(len(duplicates)),
        "pulse_reversals": int(len(reversals)),
        "first_pulse_number": float(finite_pulses[0]) if len(finite_pulses) else None,
        "last_pulse_number": float(finite_pulses[-1]) if len(finite_pulses) else None,
        "read_voltage_V": confirmed_voltage,
        "voltage_scale_to_V": voltage_scale,
        "current_scale_to_A": current_scale,
        "max_measured_voltage_deviation_V": voltage_deviation,
        "conductance_min_uS": float(np.min(finite_g)),
        "conductance_max_uS": float(np.max(finite_g)),
        "adjacent_duplicate_payloads": duplicate_payloads,
        "resistance_scale_to_ohm": resistance_scale,
        "median_resistance_over_V_div_I": resistance_ratio,
    }
    if qc["invalid_measurements"]:
        warnings.append(f"{qc['invalid_measurements']} numeric pulse rows contain invalid conductance measurements.")
    if not qc["pulse_sequence_strictly_consecutive"]:
        warnings.append("Pulse numbers are not strictly consecutive; segmentation will preserve row positions and flag this condition.")
    if voltage_deviation is not None and confirmed_voltage and voltage_deviation > abs(confirmed_voltage) * 0.01:
        warnings.append("Some measured voltage values differ from the confirmed read voltage by more than 1%.")
    if resistance_ratio is not None and not 0.9 <= resistance_ratio <= 1.1:
        warnings.append("Resistance differs from V/I by more than 10% after unit scaling.")

    return PreparedMeasurement(
        filename=parsed.filename,
        raw_bytes=parsed.raw_bytes,
        sha256=parsed.sha256,
        encoding=parsed.encoding,
        delimiter=parsed.delimiter,
        header_line=parsed.header_line,
        data=standardized,
        mapping=selected,
        units=parsed.units,
        read_voltage_V=confirmed_voltage,
        conductance_source=conductance_source,
        resistance_scale_to_ohm=resistance_scale,
        qc=qc,
        warnings=warnings,
    )
