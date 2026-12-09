"""Parsing and validation of uploaded golden dataset files.

Uploads are accepted as JSON (an array of entry objects) or CSV (a
header row plus one row per entry). Every entry is validated against
the entry schema from the platform spec:

- ``user_query`` — required, non-empty string
- ``retrieved_context`` — retrieved context / source documents, a JSON
  array (in CSV uploads the cell holds the JSON text)
- ``expected_answer`` — optional reference answer, a string
- ``evaluation_criteria`` — criteria applied during evaluation, a JSON
  object (in CSV uploads the cell holds the JSON text)

Validation collects errors for **every** invalid entry so a partially
invalid upload can be reported in a single response. Each error names
the entry position (0-based, matching the stored ``position``) and the
offending field.
"""

import csv
import io
import json
from dataclasses import dataclass
from typing import Any

from .schemas import DatasetEntryCreate

JSON_FIELDS = ("retrieved_context", "evaluation_criteria")

ENTRY_FIELDS = ("user_query", "retrieved_context", "expected_answer", "evaluation_criteria")

MAX_ENTRIES = 10_000
"""Maximum number of entries accepted in a single dataset file."""


class DatasetFileError(Exception):
    """An uploaded file cannot be parsed as a dataset at all."""


class DatasetValidationError(Exception):
    """One or more entries failed schema validation.

    ``errors`` carries the errors for every invalid entry, each naming
    the entry position and the offending field.
    """

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        super().__init__(f"{len(errors)} dataset entry validation error(s)")


@dataclass
class _RawJSON:
    """A CSV cell whose text must be interpreted as JSON."""

    value: str


def load_entries(
    filename: str | None, content: bytes
) -> list[DatasetEntryCreate]:
    """Parse and validate an uploaded dataset file.

    Returns the validated entries in file order. Raises
    :class:`DatasetFileError` when the file itself cannot be parsed
    (unsupported format, invalid JSON, missing CSV header), and
    :class:`DatasetValidationError` when any entry fails validation —
    with all entry errors collected, not just the first.
    """
    raw_entries = _parse(filename, content)
    if len(raw_entries) > MAX_ENTRIES:
        raise DatasetFileError(
            f"dataset exceeds the maximum of {MAX_ENTRIES} entries"
        )

    errors: list[dict[str, Any]] = []
    entries: list[DatasetEntryCreate] = []
    for position, raw in enumerate(raw_entries):
        entry_errors, entry = validate_entry(raw, position)
        errors.extend(entry_errors)
        if entry is not None:
            entries.append(entry)

    if errors:
        raise DatasetValidationError(errors)
    return entries


def _parse(filename: str | None, content: bytes) -> list[Any]:
    """Dispatch parsing on the uploaded filename's extension."""
    name = (filename or "").lower()
    for extension, parse in _EXTENSION_PARSERS.items():
        if name.endswith(extension):
            return parse(content)
    expected = " or ".join(SUPPORTED_EXTENSIONS)
    raise DatasetFileError(
        f"unsupported file {filename!r}: expected a {expected} dataset file"
    )


def _parse_json(content: bytes) -> list[Any]:
    """Parse a JSON upload into raw entry values."""
    try:
        payload = json.loads(content.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise DatasetFileError(f"file is not valid UTF-8 text: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetFileError(f"file is not valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise DatasetFileError("JSON dataset must be an array of entries")
    return payload


def _parse_csv(content: bytes) -> list[dict[str, Any]]:
    """Parse a CSV upload into raw entry values.

    JSON-typed fields (``retrieved_context``, ``evaluation_criteria``)
    are kept as :class:`_RawJSON` cells for validation to decode, so a
    malformed cell is reported as a per-entry error naming the field
    and position rather than a whole-file failure. Unknown columns are
    ignored; empty cells are treated as absent fields.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetFileError(f"file is not valid UTF-8 text: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise DatasetFileError("CSV dataset has no header row")
    fieldnames = [(field or "").strip() for field in reader.fieldnames]
    if "user_query" not in fieldnames:
        raise DatasetFileError("CSV header must contain a 'user_query' column")

    entries: list[dict[str, Any]] = []
    for row in reader:
        entry: dict[str, Any] = {}
        for raw_name, value in row.items():
            name = (raw_name or "").strip()
            if name not in ENTRY_FIELDS or value is None:
                continue
            value = value.strip()
            if value == "":
                continue
            if name in JSON_FIELDS:
                entry[name] = _RawJSON(value)
            else:
                entry[name] = value
        entries.append(entry)
    return entries


_EXTENSION_PARSERS = {
    ".json": _parse_json,
    ".csv": _parse_csv,
}
"""Parsers by supported file extension — the single source of truth."""

SUPPORTED_EXTENSIONS = tuple(_EXTENSION_PARSERS)
"""File extensions accepted for dataset uploads."""


def validate_entry(
    raw: Any, position: int
) -> tuple[list[dict[str, Any]], DatasetEntryCreate | None]:
    """Validate one raw entry value against the entry contract.

    Shared by dataset ingestion and the dataset entry update endpoint,
    so updates are validated with exactly the same rules as uploads.
    Returns the entry's errors (possibly several) and the validated
    entry, or None when the entry is invalid.
    """
    errors: list[dict[str, Any]] = []
    if not isinstance(raw, dict):
        errors.append(
            _error(position, None, "entry must be a JSON object")
        )
        return errors, None

    candidate: dict[str, Any] = {}

    if "user_query" not in raw:
        errors.append(_error(position, "user_query", "required field is missing"))
    else:
        value = raw["user_query"]
        if not isinstance(value, str):
            errors.append(_error(position, "user_query", "must be a string"))
        elif not value.strip():
            errors.append(
                _error(position, "user_query", "must be a non-empty string")
            )
        else:
            candidate["user_query"] = value

    _check_json_field(
        raw, "retrieved_context", list, "a JSON array", position, errors, candidate
    )
    _check_json_field(
        raw,
        "evaluation_criteria",
        dict,
        "a JSON object",
        position,
        errors,
        candidate,
    )

    expected_answer = raw.get("expected_answer")
    if expected_answer is not None:
        if not isinstance(expected_answer, str):
            errors.append(_error(position, "expected_answer", "must be a string"))
        else:
            candidate["expected_answer"] = expected_answer

    if errors:
        return errors, None
    return errors, DatasetEntryCreate(**candidate)


def _check_json_field(
    raw: dict[str, Any],
    name: str,
    kind: type,
    expected: str,
    position: int,
    errors: list[dict[str, Any]],
    candidate: dict[str, Any],
) -> None:
    """Validate one optional JSON-typed field and record its value."""
    if name not in raw:
        return
    value = raw[name]
    if value is None:
        return
    if isinstance(value, _RawJSON):
        try:
            value = json.loads(value.value)
        except json.JSONDecodeError as exc:
            errors.append(
                _error(position, name, f"must be valid JSON ({exc.msg})")
            )
            return
    if not isinstance(value, kind):
        errors.append(_error(position, name, f"must be {expected}"))
        return
    candidate[name] = value


def _error(
    position: int, field: str | None, message: str
) -> dict[str, Any]:
    """Build a single actionable validation error."""
    return {"entry": position, "field": field, "message": message}
