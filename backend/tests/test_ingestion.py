"""Unit tests for dataset file parsing and per-entry validation."""

import json

import pytest

from llm_eval.ingestion import (
    DatasetFileError,
    DatasetValidationError,
    load_entries,
)

VALID_JSON = [
    {
        "user_query": "What is the refund policy?",
        "retrieved_context": [
            {"source": "policy.md", "text": "Refunds within 30 days."}
        ],
        "expected_answer": "Refunds are allowed within 30 days.",
        "evaluation_criteria": {"metric": "faithfulness", "threshold": 0.8},
    },
    {
        "user_query": "How do I reset my password?",
        "retrieved_context": ["docs/reset.md"],
        "evaluation_criteria": {"metric": "relevance"},
    },
    {"user_query": "What are your support hours?"},
]

VALID_CSV = (
    "user_query,retrieved_context,expected_answer,evaluation_criteria\n"
    '"What is the refund policy?","[{""source"": ""policy.md""}]",'
    '"Refunds within 30 days.","{""metric"": ""faithfulness""}"\n'
    '"How do I reset my password?",,,\n'
)


def validation_errors(filename: str, content: bytes) -> list[dict]:
    """Load a dataset and return all collected validation errors."""
    with pytest.raises(DatasetValidationError) as excinfo:
        load_entries(filename, content)
    return excinfo.value.errors


def test_json_upload_with_all_fields() -> None:
    entries = load_entries(
        "dataset.json", json.dumps(VALID_JSON).encode("utf-8")
    )

    assert len(entries) == 3
    first = entries[0]
    assert first.user_query == "What is the refund policy?"
    assert first.retrieved_context == [
        {"source": "policy.md", "text": "Refunds within 30 days."}
    ]
    assert first.expected_answer == "Refunds are allowed within 30 days."
    assert first.evaluation_criteria == {"metric": "faithfulness", "threshold": 0.8}

    # Optional fields may be omitted entirely.
    assert entries[1].expected_answer is None
    assert entries[2].retrieved_context is None
    assert entries[2].evaluation_criteria is None


def test_json_upload_empty_array_is_valid() -> None:
    assert load_entries("empty.json", b"[]") == []


def test_json_missing_user_query_is_reported() -> None:
    errors = validation_errors(
        "dataset.json",
        b'[{"expected_answer": "no query"}]',
    )

    assert errors == [
        {"entry": 0, "field": "user_query", "message": "required field is missing"}
    ]


@pytest.mark.parametrize("query", ["", "   "])
def test_json_blank_user_query_is_reported(query: str) -> None:
    errors = validation_errors(
        "dataset.json", json.dumps([{"user_query": query}]).encode("utf-8")
    )

    assert errors == [
        {"entry": 0, "field": "user_query", "message": "must be a non-empty string"}
    ]


def test_json_non_string_user_query_is_reported() -> None:
    errors = validation_errors(
        "dataset.json", b'[{"user_query": 42}]'
    )

    assert errors == [
        {"entry": 0, "field": "user_query", "message": "must be a string"}
    ]


def test_json_malformed_field_types_are_reported_by_field() -> None:
    errors = validation_errors(
        "dataset.json",
        json.dumps(
            [
                {
                    "user_query": "ok",
                    "retrieved_context": "not an array",
                    "expected_answer": 123,
                    "evaluation_criteria": ["not", "an", "object"],
                }
            ]
        ).encode("utf-8"),
    )

    assert errors == [
        {"entry": 0, "field": "retrieved_context", "message": "must be a JSON array"},
        {"entry": 0, "field": "evaluation_criteria", "message": "must be a JSON object"},
        {"entry": 0, "field": "expected_answer", "message": "must be a string"},
    ]


def test_json_all_invalid_entries_are_reported_together() -> None:
    errors = validation_errors(
        "dataset.json",
        json.dumps(
            [
                {"user_query": "valid entry"},
                {"expected_answer": "missing query"},
                {"user_query": "   "},
                {"user_query": "valid again"},
                {"user_query": {"nested": "not a string"}},
            ]
        ).encode("utf-8"),
    )

    assert [error["entry"] for error in errors] == [1, 2, 4]
    assert [error["field"] for error in errors] == [
        "user_query",
        "user_query",
        "user_query",
    ]


def test_json_non_object_entry_is_reported() -> None:
    errors = validation_errors(
        "dataset.json", b'["just a string"]'
    )

    assert errors == [
        {"entry": 0, "field": None, "message": "entry must be a JSON object"}
    ]


def test_json_null_optional_fields_are_accepted() -> None:
    entries = load_entries(
        "dataset.json",
        b'[{"user_query": "q", "expected_answer": null, '
        b'"retrieved_context": null, "evaluation_criteria": null}]',
    )

    assert len(entries) == 1
    assert entries[0].expected_answer is None
    assert entries[0].retrieved_context is None
    assert entries[0].evaluation_criteria is None


def test_invalid_json_file_is_a_file_error() -> None:
    with pytest.raises(DatasetFileError, match="not valid JSON"):
        load_entries("dataset.json", b"{not json")


def test_non_array_json_file_is_a_file_error() -> None:
    with pytest.raises(DatasetFileError, match="array of entries"):
        load_entries("dataset.json", b'{"user_query": "q"}')


def test_non_utf8_file_is_a_file_error() -> None:
    with pytest.raises(DatasetFileError, match="UTF-8"):
        load_entries("dataset.json", b"\xff\xfe\x00q")


def test_csv_upload_with_all_fields() -> None:
    entries = load_entries("dataset.csv", VALID_CSV.encode("utf-8"))

    assert len(entries) == 2
    first = entries[0]
    assert first.user_query == "What is the refund policy?"
    assert first.retrieved_context == [{"source": "policy.md"}]
    assert first.expected_answer == "Refunds within 30 days."
    assert first.evaluation_criteria == {"metric": "faithfulness"}

    # Empty cells are treated as absent optional fields.
    second = entries[1]
    assert second.user_query == "How do I reset my password?"
    assert second.retrieved_context is None
    assert second.expected_answer is None
    assert second.evaluation_criteria is None


def test_csv_rows_missing_user_query_are_reported() -> None:
    csv_content = (
        "user_query,expected_answer\n"
        '"first query","answer"\n'
        ',"missing the query"\n'
    )

    errors = validation_errors("dataset.csv", csv_content.encode("utf-8"))

    assert errors == [
        {"entry": 1, "field": "user_query", "message": "required field is missing"}
    ]


def test_csv_malformed_json_cell_is_reported_by_field_and_position() -> None:
    csv_content = (
        "user_query,retrieved_context,evaluation_criteria\n"
        '"first query","[{""ok"": true}]","{""metric"": ""x""}"\n'
        '"second query",not json,"{""metric"": ""y""}"\n'
    )

    errors = validation_errors("dataset.csv", csv_content.encode("utf-8"))

    assert len(errors) == 1
    assert errors[0]["entry"] == 1
    assert errors[0]["field"] == "retrieved_context"
    assert "must be valid JSON" in errors[0]["message"]


def test_csv_wrong_json_type_in_cell_is_reported() -> None:
    csv_content = (
        "user_query,retrieved_context,evaluation_criteria\n"
        '"query","""just text""","[1, 2]"\n'
    )

    errors = validation_errors("dataset.csv", csv_content.encode("utf-8"))

    assert errors == [
        {"entry": 0, "field": "retrieved_context", "message": "must be a JSON array"},
        {
            "entry": 0,
            "field": "evaluation_criteria",
            "message": "must be a JSON object",
        },
    ]


def test_csv_all_invalid_rows_are_reported_together() -> None:
    csv_content = (
        "user_query,retrieved_context\n"
        '"row0","[]"\n'
        ",[]\n"
        '"row2",not json\n'
    )

    errors = validation_errors("dataset.csv", csv_content.encode("utf-8"))

    assert [error["entry"] for error in errors] == [1, 2]
    assert [error["field"] for error in errors] == [
        "user_query",
        "retrieved_context",
    ]


def test_csv_unknown_columns_are_ignored() -> None:
    csv_content = (
        "user_query,extra_column\n"
        "a query,ignored value\n"
    )

    entries = load_entries("dataset.csv", csv_content.encode("utf-8"))

    assert len(entries) == 1
    assert entries[0].user_query == "a query"


def test_csv_without_user_query_column_is_a_file_error() -> None:
    csv_content = "expected_answer,retrieved_context\nanswer,[]\n"

    with pytest.raises(DatasetFileError, match="user_query"):
        load_entries("dataset.csv", csv_content.encode("utf-8"))


def test_csv_without_header_is_a_file_error() -> None:
    with pytest.raises(DatasetFileError, match="header"):
        load_entries("dataset.csv", b"")


def test_csv_with_bom_is_accepted() -> None:
    csv_content = (
        "\ufeffuser_query,expected_answer\n"
        "a query,an answer\n"
    )

    entries = load_entries("dataset.csv", csv_content.encode("utf-8"))

    assert len(entries) == 1
    assert entries[0].user_query == "a query"
    assert entries[0].expected_answer == "an answer"


def test_unsupported_file_extension_is_a_file_error() -> None:
    with pytest.raises(DatasetFileError, match="unsupported file"):
        load_entries("dataset.txt", b"user_query\na query\n")


def test_unsupported_extension_error_lists_supported_extensions() -> None:
    with pytest.raises(DatasetFileError) as excinfo:
        load_entries("dataset.txt", b"user_query\na query\n")

    assert str(excinfo.value) == (
        "unsupported file 'dataset.txt': expected a .json or .csv dataset file"
    )


def test_too_many_entries_is_a_file_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("llm_eval.ingestion.MAX_ENTRIES", 2)
    payload = json.dumps([{"user_query": f"q{index}"} for index in range(3)])

    with pytest.raises(DatasetFileError, match="maximum"):
        load_entries("dataset.json", payload.encode("utf-8"))
