import math
import re
from typing import Any, Optional

from .consistency_schemas import (
    ComparedValue,
    ConsistencyStatus,
    FieldConsistencyResult,
)

from ..qualification_normalizer import (
    normalize_academic_score,
    normalize_degree,
)
from ..qualification_schemas import SourceOrigin

from ..normalization_rules import clean_lookup_text


DOCUMENT_TYPES = ("resume", "transcript", "certificate")


def _document_parts(document: Optional[dict]) -> tuple[dict, dict]:
    """Return metadata and extracted data from a structured document."""

    if not isinstance(document, dict):
        return {}, {}

    metadata = document.get("metadata", {})
    data = document.get("data", document)

    if not isinstance(metadata, dict):
        metadata = {}

    if not isinstance(data, dict):
        data = {}

    return metadata, data


def _build_source_reference(
    document_type: str,
    document: dict,
    field_path: str,
    value: Any,
) -> SourceOrigin:
    """Build a source reference without inventing unavailable metadata."""
    metadata, _ = _document_parts(document)
    source_file = (
        metadata.get("source_file")
        or metadata.get("file_name")
    )
    page_number = metadata.get("page_number")
    if not isinstance(page_number, int) or isinstance(page_number, bool):
        page_number = None
    source_text = _clean_text(value)
    return SourceOrigin(
        document_type=document_type,
        field_path=field_path,
        source_file=source_file,
        page_number=page_number,
        source_text=source_text,
    )


def _clean_text(value: Any) -> Optional[str]:
    """Perform conservative text cleanup for comparisons."""

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    text = re.sub(r"\s+", " ", text)
    return text


def _basic_text_key(value: str) -> str:
    """
    Normalize case, whitespace and punctuation for comparison.

    This is deliberately conservative. Institution aliases and
    broader terminology normalization belong to task 3.7.6.
    """

    value = value.casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _name_key(value: str) -> str:
    """
    Normalize candidate names conservatively.

    Handles case, punctuation and whitespace differences.
    Does not reorder name parts or remove initials because
    those changes could incorrectly merge different people.
    """
    return _basic_text_key(value)


def _institution_key(value: str) -> str:
    """
    Normalize common institution-name abbreviations.

    Only applies conservative terminology normalization.
    Does not use fuzzy matching or assume that similarly
    named institutions are the same organization.
    """
    key = clean_lookup_text(value)

    aliases = {
        "univ": "university",
        "universities": "university",
        "inst": "institute",
        "insts": "institute",
        "coll": "college",
        "colls": "college",
        "engg": "engineering",
        "tech": "technology",
    }

    tokens = [
        aliases.get(token, token)
        for token in key.split()
    ]

    return " ".join(tokens)


def _collect_candidate_names(documents: dict) -> list[ComparedValue]:
    values = []
    for document_type, document in documents.items():
        _, data = _document_parts(document)
        name = _clean_text(data.get("candidate_name"))
        if name:
            values.append(
                ComparedValue(
                    document_type=document_type,
                    value=name,
                    source=_build_source_reference(
                        document_type=document_type,
                        document=document,
                        field_path="data.candidate_name",
                        value=name,
                    ),
                )
            )
    return values


def _collect_education_values(
    documents: dict,
    field_name: str,
) -> list[ComparedValue]:
    """Collect education values with their original document references."""
    values = []
    for document_type, document in documents.items():
        _, data = _document_parts(document)
        if document_type == "resume":
            education_records = data.get("education", []) or []
            if not isinstance(education_records, list):
                continue
            for index, record in enumerate(education_records):
                if not isinstance(record, dict):
                    continue
                value = _clean_text(record.get(field_name))
                if value:
                    field_path = f"data.education[{index}].{field_name}"
                    values.append(
                        ComparedValue(
                            document_type=document_type,
                            value=value,
                            source=_build_source_reference(
                                document_type=document_type,
                                document=document,
                                field_path=field_path,
                                value=value,
                            ),
                        )
                    )
        else:
            value = _clean_text(data.get(field_name))
            if value:
                values.append(
                    ComparedValue(
                        document_type=document_type,
                        value=value,
                        source=_build_source_reference(
                            document_type=document_type,
                            document=document,
                            field_path=f"data.{field_name}",
                            value=value,
                        ),
                    )
                )
    return values


def _build_missing_value_warnings(
    documents: dict,
    values: list[ComparedValue],
    expected_document_types: tuple[str, ...],
    field_name: str,
) -> list[str]:
    """Describe documents or fields that were unavailable for comparison."""
    documents_with_values = {
        item.document_type for item in values
    }
    warnings = []
    for document_type in expected_document_types:
        if document_type not in documents:
            warnings.append(
                f"{document_type.capitalize()} document was not supplied; "
                f"{field_name} could not be checked."
            )
        elif document_type not in documents_with_values:
            warnings.append(
                f"{field_name} was missing or empty in the "
                f"{document_type} document."
            )
    return warnings


def _compare_text_values(
    field_name: str,
    values: list[ComparedValue],
    normalizer=None,
    missing_warnings: Optional[list[str]] = None,
) -> FieldConsistencyResult:
    """Compare textual values while retaining their original forms."""

    warnings = missing_warnings or []

    if len(values) < 2:
        return FieldConsistencyResult(
            field_name=field_name,
            status=ConsistencyStatus.NOT_ASSESSED,
            compared_values=values,
            explanation=(
                "At least two documents must contain this field "
                "to perform a cross-document comparison."
            ),
            warnings=warnings,
        )

    keys = []

    for item in values:
        if normalizer:
            key = normalizer(item.value)
        else:
            key = _basic_text_key(item.value)

        keys.append(key)

    unique_keys = set(keys)

    if len(unique_keys) == 1:
        return FieldConsistencyResult(
            field_name=field_name,
            status=ConsistencyStatus.CONSISTENT,
            compared_values=values,
            explanation=(
                f"The available {field_name} values are consistent "
                "across the supplied documents."
            ),
            warnings=warnings,
        )

    # More than one distinct value from the same document can indicate
    # multiple legitimate education records rather than a contradiction.
    documents_with_multiple_values = {
        item.document_type
        for item in values
    }

    counts_by_document = {}

    for item, key in zip(values, keys):
        counts_by_document.setdefault(item.document_type, set()).add(key)

    ambiguous_documents = [
        document_type
        for document_type, document_values in counts_by_document.items()
        if len(document_values) > 1
    ]

    if ambiguous_documents:
        return FieldConsistencyResult(
            field_name=field_name,
            status=ConsistencyStatus.NEEDS_REVIEW,
            compared_values=values,
            explanation=(
                f"Multiple distinct {field_name} values were found. "
                "The records need contextual review before a mismatch "
                "can be confirmed."
            ),
            warnings=warnings + [
                "Multiple values may represent separate education records."
            ],
        )

    return FieldConsistencyResult(
        field_name=field_name,
        status=ConsistencyStatus.INCONSISTENT,
        compared_values=values,
        explanation=(
            f"The available {field_name} values differ across "
            "the supplied documents."
        ),
        warnings=warnings,
    )


def _degree_key(value: str) -> str:
    """Use existing degree normalization without discarding unknown values."""

    normalized = normalize_degree(value)

    degree = normalized.get("normalized_degree") or value
    specialization = (
        normalized.get("normalized_specialization") or ""
    )

    return (
        _basic_text_key(degree)
        + "|"
        + _basic_text_key(specialization)
    )


def _year_key(value: str) -> str:
    """
    Normalize clearly identifiable graduation years.

    Handles integer years and values such as 2025.0.
    Ambiguous year ranges are preserved rather than guessed.
    """
    cleaned = _clean_text(value)

    if cleaned is None:
        return ""

    match = re.fullmatch(r"(\d{4})(?:\.0+)?", cleaned)

    if match:
        return match.group(1)

    return _basic_text_key(cleaned)


def _collect_cgpa_values(documents: dict) -> list[tuple[ComparedValue, Any]]:
    """
    Collect CGPA values only.

    Resume CGPA is constrained to a 10-point scale by the existing
    extraction schema. Transcript CGPA uses its supplied cgpa_scale.
    SGPA values are intentionally excluded.
    """

    values = []

    for document_type, document in documents.items():
        _, data = _document_parts(document)

        if document_type == "resume":
            education_records = data.get("education", []) or []

            if not isinstance(education_records, list):
                continue

            for index, record in enumerate(education_records):
                if not isinstance(record, dict):
                    continue

                raw_value = record.get("cgpa")

                if raw_value is None:
                    continue

                score = normalize_academic_score(
                    value=raw_value,
                    metric="cgpa",
                    scale_maximum=10.0,
                )

                values.append(
                    (
                        ComparedValue(
                            document_type=document_type,
                            value=str(raw_value),
                            source=_build_source_reference(
                                document_type=document_type,
                                document=document,
                                field_path=f"data.education[{index}].cgpa",
                                value=raw_value,
                            ),
                        ),
                        score,
                    )
                )

        elif document_type == "transcript":
            raw_value = data.get("cgpa")

            if raw_value is None:
                continue

            score = normalize_academic_score(
                value=raw_value,
                metric="cgpa",
                scale_maximum=data.get("cgpa_scale"),
            )

            values.append(
                (
                    ComparedValue(
                        document_type=document_type,
                        value=str(raw_value),
                        source=_build_source_reference(
                            document_type=document_type,
                            document=document,
                            field_path="data.cgpa",
                            value=raw_value,
                        ),
                    ),
                    score,
                )
            )

    return values


def _compare_cgpa(
    documents: dict,
    missing_warnings: Optional[list[str]] = None,
) -> FieldConsistencyResult:
    warnings = missing_warnings or []
    collected = _collect_cgpa_values(documents)

    compared_values = [item[0] for item in collected]

    if len(collected) < 2:
        return FieldConsistencyResult(
            field_name="cgpa",
            status=ConsistencyStatus.NOT_ASSESSED,
            compared_values=compared_values,
            explanation=(
                "At least two documents must contain CGPA values "
                "to perform this comparison."
            ),
            warnings=warnings,
        )

    ratios = []

    for _, score in collected:
        if score.normalized_ratio is None:
            return FieldConsistencyResult(
                field_name="cgpa",
                status=ConsistencyStatus.NOT_ASSESSED,
                compared_values=compared_values,
                explanation=(
                    "CGPA values could not be compared because one "
                    "or more values did not have a usable scale."
                ),
                warnings=warnings + [
                    "Cross-scale CGPA comparison was unavailable."
                ],
            )

        ratios.append(score.normalized_ratio)

    reference_ratio = ratios[0]

    if all(
        math.isclose(
            ratio,
            reference_ratio,
            rel_tol=0.0,
            abs_tol=1e-6,
        )
        for ratio in ratios[1:]
    ):
        return FieldConsistencyResult(
            field_name="cgpa",
            status=ConsistencyStatus.CONSISTENT,
            compared_values=compared_values,
            explanation=(
                "The available CGPA values are equivalent after "
                "normalization to their respective scales."
            ),
            warnings=warnings,
        )

    return FieldConsistencyResult(
        field_name="cgpa",
        status=ConsistencyStatus.INCONSISTENT,
        compared_values=compared_values,
        explanation=(
            "The available CGPA values differ after normalization "
            "to their respective scales."
        ),
        warnings=warnings,
    )


def compare_candidate_documents(
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
) -> dict[str, FieldConsistencyResult]:
    """
    Compare candidate identity and academic details across documents.

    Implements Phase 3.7.1 through Phase 3.7.5.
    """

    documents = {
        "resume": resume_document,
        "transcript": transcript_document,
        "certificate": certificate_document,
    }

    documents = {
        document_type: document
        for document_type, document in documents.items()
        if document is not None
    }

    candidate_names = _collect_candidate_names(documents)

    degrees = _collect_education_values(
        documents,
        "degree",
    )

    institutions = _collect_education_values(
        documents,
        "institution",
    )

    graduation_years = _collect_education_values(
        documents,
        "graduation_year",
    )

    candidate_name_warnings = _build_missing_value_warnings(
        documents,
        candidate_names,
        DOCUMENT_TYPES,
        "candidate_name",
    )
    degree_warnings = _build_missing_value_warnings(
        documents,
        degrees,
        DOCUMENT_TYPES,
        "degree",
    )
    institution_warnings = _build_missing_value_warnings(
        documents,
        institutions,
        DOCUMENT_TYPES,
        "institution",
    )
    graduation_year_warnings = _build_missing_value_warnings(
        documents,
        graduation_years,
        DOCUMENT_TYPES,
        "graduation_year",
    )
    cgpa_document_types = ("resume", "transcript")
    cgpa_values = [item[0] for item in _collect_cgpa_values(documents)]
    cgpa_warnings = _build_missing_value_warnings(
        documents,
        cgpa_values,
        cgpa_document_types,
        "cgpa",
    )

    return {
        "candidate_name": _compare_text_values(
            "candidate_name",
            candidate_names,
            normalizer=_name_key,
            missing_warnings=candidate_name_warnings,
        ),
        "degree": _compare_text_values(
            "degree",
            degrees,
            normalizer=_degree_key,
            missing_warnings=degree_warnings,
        ),
        "institution": _compare_text_values(
            "institution",
            institutions,
            normalizer=_institution_key,
            missing_warnings=institution_warnings,
        ),
        "graduation_year": _compare_text_values(
            "graduation_year",
            graduation_years,
            normalizer=_year_key,
            missing_warnings=graduation_year_warnings,
        ),
        "cgpa": _compare_cgpa(
            documents,
            missing_warnings=cgpa_warnings,
        ),
    }
