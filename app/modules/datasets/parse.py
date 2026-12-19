"""Dataset parsing and validation (pure): CSV or JSON in, typed rows and row errors out.

* Encoding: UTF-8 (a BOM is accepted). CSV delimiter: comma, semicolon or tab (sniffed).
* Types are inferred per column from non-empty values: bool, int, decimal, lat, lng, date, text.
  A column takes a type when at least 90% of its values parse as that type; the values that do
  not are reported as row errors (with the CSV line number) and set to empty.
* Localized pairs: `name_en` + `name_ar` become one logical field `name` that templates read in
  the page's locale.
"""

import csv
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

ColumnType = Literal["text", "int", "decimal", "bool", "lat", "lng", "date"]
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
TRUE = {"true", "yes", "y", "1"}
FALSE = {"false", "no", "n", "0"}
TYPE_THRESHOLD = 0.9
MAX_CELL = 5000


class DatasetError(ValueError):
    pass


@dataclass
class Column:
    name: str
    type: ColumnType
    non_empty: int
    sample: list[str] = field(default_factory=list)
    localized_base: str | None = None


@dataclass
class RowIssue:
    line: int  # CSV line (header is line 1) or JSON array index + 1
    column: str | None
    message: str


@dataclass
class ParsedDataset:
    columns: list[Column]
    rows: list[dict[str, Any]]
    issues: list[RowIssue]
    localized: list[str]

    @property
    def field_names(self) -> set[str]:
        return {c.name for c in self.columns}


def parse_bool(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered in TRUE:
        return True
    if lowered in FALSE:
        return False
    return None


def parse_int(value: str) -> int | None:
    text = value.strip().replace(",", "")
    if re.fullmatch(r"[-+]?\d{1,15}", text):
        return int(text)
    return None


def parse_decimal(value: str) -> float | None:
    text = value.strip().replace(",", "")
    if not re.fullmatch(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", text):
        return None
    number = float(text)
    return number if math.isfinite(number) else None  # "1e999" overflows to infinity


def parse_date(value: str) -> str | None:
    try:
        return date.fromisoformat(value.strip()[:10]).isoformat()
    except ValueError:
        return None


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetError("File must be UTF-8 encoded") from exc


def read_records(data: bytes, filename: str) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    """Raw string records with their line numbers."""
    text = _decode(data)
    if filename.lower().endswith(".json") or text.lstrip().startswith(("[", "{")):
        return _read_json(text)
    return _read_csv(text)


def _read_csv(text: str) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    sample = text[:4096]
    try:
        dialect: Any = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    try:
        header = next(reader)
    except StopIteration as exc:
        raise DatasetError("The file is empty") from exc
    header = [h.strip() for h in header]
    _check_header(header)
    records: list[tuple[int, dict[str, str]]] = []
    for values in reader:
        line = reader.line_num
        if not any(v.strip() for v in values):
            continue
        record = {name: (values[i] if i < len(values) else "") for i, name in enumerate(header)}
        if len(values) > len(header):
            record["__extra__"] = str(len(values) - len(header))
        records.append((line, record))
    return header, records


def _read_json(text: str) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid JSON: {exc.msg} (line {exc.lineno})") from exc
    except (ValueError, RecursionError) as exc:
        raise DatasetError("JSON has a number that is too long or is nested too deeply") from exc
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        payload = payload["rows"]
    if not isinstance(payload, list) or not all(isinstance(r, dict) for r in payload):
        raise DatasetError('JSON must be an array of objects (or {"rows": [...]})')
    header: list[str] = []
    for item in payload:
        for key in item:
            if key not in header:
                header.append(str(key))
    _check_header(header)
    records = []
    for i, item in enumerate(payload):
        record = {}
        for key in header:
            value = item.get(key)
            if value is None:
                record[key] = ""
            elif isinstance(value, bool):
                record[key] = "true" if value else "false"
            elif isinstance(value, str | int | float):
                record[key] = str(value)
            else:
                record[key] = json.dumps(value, ensure_ascii=False)
        records.append((i + 1, record))
    return header, records


def _check_header(header: Sequence[str]) -> None:
    if not header:
        raise DatasetError("No columns found")
    seen: set[str] = set()
    for name in header:
        if not NAME_RE.match(name):
            raise DatasetError(
                f"Column name {name!r} is not valid: use letters, digits and underscores"
            )
        if name in seen:
            raise DatasetError(f"Duplicate column {name!r}")
        seen.add(name)


def infer_type(name: str, values: Sequence[str]) -> ColumnType:
    present = [v for v in values if v.strip()]
    if not present:
        return "text"
    lowered = name.lower()

    def share(parse: Any) -> float:
        return sum(parse(v) is not None for v in present) / len(present)

    if lowered in ("lat", "latitude") and share(_lat) >= TYPE_THRESHOLD:
        return "lat"
    if lowered in ("lng", "lon", "long", "longitude") and share(_lng) >= TYPE_THRESHOLD:
        return "lng"
    # "0/1" only columns are ints unless the name reads like a flag.
    if (
        share(parse_bool) >= TYPE_THRESHOLD
        and all(v.strip().lower() in TRUE | FALSE for v in present[:50])
        and (
            not all(v.strip() in ("0", "1") for v in present) or lowered.startswith(("is_", "has_"))
        )
    ):
        return "bool"
    if share(parse_int) >= TYPE_THRESHOLD:
        return "int"
    if share(parse_decimal) >= TYPE_THRESHOLD:
        return "decimal"
    if share(parse_date) >= TYPE_THRESHOLD:
        return "date"
    return "text"


def _lat(value: str) -> float | None:
    number = parse_decimal(value)
    return number if number is not None and -90 <= number <= 90 else None


def _lng(value: str) -> float | None:
    number = parse_decimal(value)
    return number if number is not None and -180 <= number <= 180 else None


PARSERS: dict[ColumnType, Any] = {
    "int": parse_int,
    "decimal": parse_decimal,
    "bool": parse_bool,
    "lat": _lat,
    "lng": _lng,
    "date": parse_date,
}


def parse_dataset(
    data: bytes, filename: str, *, max_rows: int = 50_000, max_columns: int = 80
) -> ParsedDataset:
    header, records = read_records(data, filename)
    if len(header) > max_columns:
        raise DatasetError(f"Too many columns ({len(header)} > {max_columns})")
    if len(records) > max_rows:
        raise DatasetError(f"Too many rows ({len(records)} > {max_rows})")
    if not records:
        raise DatasetError("The file has a header but no rows")

    columns = []
    for name in header:
        values = [r.get(name, "") for _, r in records]
        ctype = infer_type(name, values)
        present = [v for v in values if v.strip()]
        columns.append(Column(name, ctype, len(present), [v[:60] for v in present[:3]]))
    names = {c.name for c in columns}
    localized = sorted(
        c.name[:-3] for c in columns if c.name.endswith("_en") and f"{c.name[:-3]}_ar" in names
    )
    for column in columns:
        if column.name[:-3] in localized and column.name[-3:] in ("_en", "_ar"):
            column.localized_base = column.name[:-3]

    issues: list[RowIssue] = []
    rows: list[dict[str, Any]] = []
    for line, record in records:
        if "__extra__" in record:
            issues.append(RowIssue(line, None, f"{record.pop('__extra__')} extra value(s) ignored"))
        row: dict[str, Any] = {}
        for column in columns:
            raw = record.get(column.name, "")
            if len(raw) > MAX_CELL:
                issues.append(RowIssue(line, column.name, f"Value longer than {MAX_CELL} chars"))
                raw = raw[:MAX_CELL]
            raw = raw.strip()
            if not raw:
                row[column.name] = None if column.type != "text" else ""
                continue
            parser = PARSERS.get(column.type)
            if parser is None:
                row[column.name] = raw
                continue
            value = parser(raw)
            if value is None:
                issues.append(
                    RowIssue(line, column.name, f"{raw[:40]!r} is not a valid {column.type}")
                )
            row[column.name] = value
        rows.append(row)
    return ParsedDataset(columns, rows, issues, localized)


def preview_columns(columns: Sequence[Column]) -> list[dict[str, Any]]:
    return [
        {
            "name": c.name,
            "type": c.type,
            "nonEmpty": c.non_empty,
            "sample": c.sample,
            "localizedBase": c.localized_base,
        }
        for c in columns
    ]
