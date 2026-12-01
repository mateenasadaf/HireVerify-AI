
from typing import Any

from ..qualification_schemas import SourceOrigin


def build_requirement_source(
    requirement: dict[str, Any],
    field_path: str,
) -> tuple[list[SourceOrigin], list[str]]:
    """
    Convert extracted job-description evidence into SourceOrigin
    records without inventing missing source information.
    """

    evidence = requirement.get("evidence")

    if not isinstance(evidence, dict):
        return [], [
            "Job-description evidence is missing or unavailable."
        ]

    source_type = evidence.get("source_type")
    page_number = evidence.get("page_number")
    source_text = evidence.get("source_text")

    if not source_type and not source_text and page_number is None:
        return [], [
            "Job-description evidence contains no usable source details."
        ]

    valid_page_number = (
        page_number
        if isinstance(page_number, int)
        and not isinstance(page_number, bool)
        and page_number >= 1
        else None
    )

    valid_source_text = (
        source_text.strip()
        if isinstance(source_text, str) and source_text.strip()
        else None
    )

    source = SourceOrigin(
        document_type=(
            str(source_type).strip()
            if source_type
            else "job_description"
        ),
        field_path=field_path,
        source_file=None,
        page_number=valid_page_number,
        source_text=valid_source_text,
    )

    warnings = []

    if valid_page_number is None:
        warnings.append(
            "The job-description evidence does not contain a valid page number."
        )

    if valid_source_text is None:
        warnings.append(
            "The job-description evidence does not contain extracted source text."
        )

    return [source], warnings
