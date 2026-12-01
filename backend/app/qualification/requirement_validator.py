
from typing import Any


VALID_PRIORITIES = {
    "mandatory",
    "preferred",
    "unspecified",
}

VALID_STATUSES = {
    "extracted",
    "not_specified",
    "no_source_text",
}

REQUIRED_FIELDS = {
    "education": [],
    "degree_specialization": [
        "degree_type",
        "degree_level",
        "specialization",
    ],
    "academic_performance": [
        "metric",
        "minimum_value",
    ],
    "technical_skill": [
        "skill_name",
    ],
    "certification": [
        "certification_name",
    ],
    "experience": [
        "minimum_value",
        "unit",
        "experience_type",
    ],
}


def _get_records(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect records from all supported extractor output shapes."""
    records = []

    requirements = result.get("requirements", [])
    if isinstance(requirements, list):
        records.extend(
            item for item in requirements
            if isinstance(item, dict)
        )

    for field in ("mandatory_skills", "preferred_skills"):
        items = result.get(field, [])
        if isinstance(items, list):
            records.extend(
                item for item in items
                if isinstance(item, dict)
            )

    return records


def _record_identity(record: dict[str, Any]) -> tuple:
    """Build a stable identity for duplicate detection."""
    category = record.get("category")

    identity_fields = {
        "education": ("education_level", "original_text"),
        "degree_specialization": (
            "degree_type",
            "specialization",
        ),
        "academic_performance": (
            "metric",
            "minimum_value",
            "scale_maximum",
        ),
        "technical_skill": ("skill_name",),
        "certification": ("certification_name",),
        "experience": (
            "minimum_value",
            "maximum_value",
            "unit",
            "experience_type",
        ),
    }

    fields = identity_fields.get(category, ("original_text",))

    return (
        category,
        *(str(record.get(field, "")).strip().casefold() for field in fields),
        record.get("priority", "unspecified"),
        (record.get("evidence") or {}).get("page_number"),
    )


def _validate_record(
    record: dict[str, Any],
    index: int,
    errors: list[str],
    warnings: list[str],
) -> None:
    """Validate one extracted requirement record."""

    prefix = f"Record {index}"

    category = record.get("category")

    if not category:
        errors.append(f"{prefix}: missing category.")
        return

    if category not in REQUIRED_FIELDS:
        errors.append(
            f"{prefix}: unsupported category '{category}'."
        )
        return

    for field in REQUIRED_FIELDS[category]:
        value = record.get(field)

        if value is None or (
            isinstance(value, str) and not value.strip()
        ):
            errors.append(
                f"{prefix}: missing required field '{field}'."
            )

    priority = record.get("priority", "unspecified")

    if priority not in VALID_PRIORITIES:
        errors.append(
            f"{prefix}: invalid priority '{priority}'."
        )

    evidence = record.get("evidence")

    if not isinstance(evidence, dict):
        errors.append(f"{prefix}: missing or invalid evidence object.")
    else:
        page_number = evidence.get("page_number")

        if (
            not isinstance(page_number, int)
            or isinstance(page_number, bool)
            or page_number < 1
        ):
            errors.append(
                f"{prefix}: evidence page_number must be a positive integer."
            )

        source_text = evidence.get("source_text")

        if not isinstance(source_text, str) or not source_text.strip():
            errors.append(
                f"{prefix}: evidence source_text is missing or empty."
            )

        if not evidence.get("source_type"):
            warnings.append(
                f"{prefix}: evidence source_type is not specified."
            )

    original_text = record.get("original_text")

    if not isinstance(original_text, str) or not original_text.strip():
        errors.append(
            f"{prefix}: original_text is missing or empty."
        )

    if category == "degree_specialization":
        if record.get("degree_level") not in {"bachelor", "master"}:
            errors.append(
                f"{prefix}: unsupported degree_level."
            )

    if category == "academic_performance":
        if record.get("metric") not in {"CGPA", "GPA", "percentage"}:
            errors.append(
                f"{prefix}: unsupported academic metric."
            )

        value = record.get("minimum_value")
        scale = record.get("scale_maximum")

        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(
                f"{prefix}: academic threshold must be numeric."
            )
        elif value < 0:
            errors.append(
                f"{prefix}: academic threshold cannot be negative."
            )

        if scale is not None:
            if not isinstance(scale, (int, float)) or isinstance(scale, bool):
                errors.append(
                    f"{prefix}: academic scale maximum must be numeric."
                )
            elif isinstance(value, (int, float)) and scale <= value:
                errors.append(
                    f"{prefix}: academic scale maximum must exceed the threshold."
                )

    if category == "experience":
        minimum = record.get("minimum_value")
        maximum = record.get("maximum_value")
        minimum_years = record.get("minimum_years")

        if (
            not isinstance(minimum, (int, float))
            or isinstance(minimum, bool)
            or minimum < 0
        ):
            errors.append(
                f"{prefix}: experience minimum must be a non-negative number."
            )

        if maximum is not None:
            if (
                not isinstance(maximum, (int, float))
                or isinstance(maximum, bool)
                or maximum < minimum
            ):
                errors.append(
                    f"{prefix}: experience maximum must be numeric and "
                    "greater than or equal to the minimum."
                )

        if record.get("unit", "").lower() not in {
            "year", "years", "yr", "yrs", "month", "months"
        }:
            errors.append(
                f"{prefix}: unsupported experience unit."
            )

        if (
            not isinstance(minimum_years, (int, float))
            or isinstance(minimum_years, bool)
            or minimum_years < 0
        ):
            errors.append(
                f"{prefix}: normalized minimum_years is invalid."
            )


def validate_job_requirements(
    *extraction_results: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate extracted requirements from all Phase 3.2 extractors.

    Checks structure, evidence, priority, job IDs, extraction statuses,
    numeric values and duplicate records.
    """
    errors = []
    warnings = []
    all_records = []
    job_ids = set()
    extractor_statuses = []

    for result_index, result in enumerate(extraction_results, start=1):
        if not isinstance(result, dict):
            errors.append(
                f"Extractor result {result_index} is not a dictionary."
            )
            continue

        job_id = result.get("job_id")
        if job_id is not None:
            job_ids.add(job_id)

        status = result.get("status")

        if status not in VALID_STATUSES:
            errors.append(
                f"Extractor result {result_index}: invalid status '{status}'."
            )
        else:
            extractor_statuses.append(status)

        records = _get_records(result)

        if status == "extracted" and not records:
            errors.append(
                f"Extractor result {result_index}: status is 'extracted' "
                "but no requirement records were returned."
            )

        if status == "not_specified" and records:
            errors.append(
                f"Extractor result {result_index}: status is "
                "'not_specified' but records were returned."
            )

        if status == "no_source_text":
            if records:
                errors.append(
                    f"Extractor result {result_index}: records exist "
                    "despite 'no_source_text' status."
                )
            else:
                warnings.append(
                    f"Extractor result {result_index}: source text was "
                    "unavailable; extraction could not be evaluated."
                )

        all_records.extend(records)

    if len(job_ids) > 1:
        errors.append(
            f"Multiple job IDs found in one validation batch: "
            f"{sorted(job_ids)}."
        )

    seen = set()

    for index, record in enumerate(all_records, start=1):
        _validate_record(record, index, errors, warnings)

        identity = _record_identity(record)

        if identity in seen:
            errors.append(
                f"Record {index}: duplicate requirement detected."
            )
        else:
            seen.add(identity)

    counts = {
        "total_requirements": len(all_records),
        "mandatory": sum(
            item.get("priority") == "mandatory"
            for item in all_records
        ),
        "preferred": sum(
            item.get("priority") == "preferred"
            for item in all_records
        ),
        "unspecified": sum(
            item.get("priority", "unspecified") == "unspecified"
            for item in all_records
        ),
    }

    is_valid = len(errors) == 0

    return {
        "job_id": next(iter(job_ids)) if len(job_ids) == 1 else None,
        "status": "valid" if is_valid else "invalid",
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            **counts,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "extractor_results_checked": len(extraction_results),
        },
        "message": (
            "All extracted requirement records passed structural validation."
            if is_valid
            else "Requirement validation found structural errors."
        ),
    }
