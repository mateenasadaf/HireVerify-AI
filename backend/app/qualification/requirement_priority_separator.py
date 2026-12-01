
from typing import Any


VALID_PRIORITIES = {
    "mandatory",
    "preferred",
    "unspecified",
}


def _collect_requirements(
    extraction_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect requirement records from the individual extractor outputs."""

    collected = []

    for result in extraction_results:
        if not isinstance(result, dict):
            continue

        # Extractors such as education, degree, academic, certification
        # and experience return their records under "requirements".
        requirements = result.get("requirements", [])

        if isinstance(requirements, list):
            collected.extend(
                item for item in requirements
                if isinstance(item, dict)
            )

        # The technical skill extractor returns two separate lists.
        for field in ("mandatory_skills", "preferred_skills"):
            items = result.get(field, [])

            if isinstance(items, list):
                collected.extend(
                    item for item in items
                    if isinstance(item, dict)
                )

    return collected


def separate_requirement_priorities(
    *extraction_results: dict[str, Any],
) -> dict[str, Any]:
    """
    Combine extracted requirements and separate them by priority.

    Unspecified requirements are deliberately retained rather than
    being incorrectly classified as mandatory or preferred.
    """
    results = list(extraction_results)
    collected = _collect_requirements(results)

    grouped = {
        "mandatory": [],
        "preferred": [],
        "unspecified": [],
    }

    for item in collected:
        # Copy the item so that the original extraction result
        # is not modified.
        requirement = dict(item)

        priority = str(
            requirement.get("priority", "unspecified")
        ).lower().strip()

        if priority not in VALID_PRIORITIES:
            priority = "unspecified"

        requirement["priority"] = priority
        grouped[priority].append(requirement)

    job_ids = {
        result.get("job_id")
        for result in results
        if isinstance(result, dict) and result.get("job_id") is not None
    }

    job_id = next(iter(job_ids)) if len(job_ids) == 1 else None

    return {
        "job_id": job_id,
        "status": "separated",
        "mandatory": grouped["mandatory"],
        "preferred": grouped["preferred"],
        "unspecified": grouped["unspecified"],
        "summary": {
            "total_requirements": len(collected),
            "mandatory_count": len(grouped["mandatory"]),
            "preferred_count": len(grouped["preferred"]),
            "unspecified_count": len(grouped["unspecified"]),
        },
        "message": (
            "Requirements grouped by mandatory, preferred "
            "and unspecified priority."
        ),
    }
