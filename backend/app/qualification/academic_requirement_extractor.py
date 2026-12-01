
import re
from typing import Any


NUMBER = r"\d+(?:\.\d+)?"

# Examples:
# Minimum CGPA of 7.5
# Minimum GPA: 3.0/4.0
# At least 70%
# Not less than 75 percent
MINIMUM_PATTERN = re.compile(
    rf"""
    \b
    (?:minimum|min\.?|at\s+least|not\s+less\s+than|
       greater\s+than\s+or\s+equal\s+to|>=)
    \s*
    (?:(CGPA|GPA|percentage|percent)\s*)?
    (?:of\s*|:\s*)?
    ({NUMBER})
    (?:\s*/\s*({NUMBER}))?
    \s*(CGPA|GPA|percentage|percent|%)?
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Also recognize an explicitly stated metric/value pair, such as
# "CGPA: 8.0" or "GPA of 3.5/4.0".
METRIC_VALUE_PATTERN = re.compile(
    rf"""
    \b(CGPA|GPA|percentage|percent)
    \s*(?:of\s*|:\s*)?
    ({NUMBER})
    (?:\s*/\s*({NUMBER}))?
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _normalise_metric(value: str | None) -> str | None:
    if not value:
        return None

    lowered = value.lower()

    if lowered == "cgpa":
        return "CGPA"
    if lowered == "gpa":
        return "GPA"
    if lowered in {"percentage", "percent", "%"}:
        return "percentage"

    return None


def _extract_threshold(line: str) -> dict[str, Any] | None:
    """Extract one explicit academic metric and its numeric threshold."""

    minimum_match = MINIMUM_PATTERN.search(line)

    if minimum_match:
        metric = _normalise_metric(
            minimum_match.group(1) or minimum_match.group(4)
        )

        if metric is None:
            # A minimum value without an identifiable metric is ambiguous.
            return None

        return {
            "metric": metric,
            "minimum_value": float(minimum_match.group(2)),
            "scale_maximum": (
                float(minimum_match.group(3))
                if minimum_match.group(3)
                else None
            ),
            "priority": "mandatory",
            "threshold_type": "minimum",
        }

    metric_match = METRIC_VALUE_PATTERN.search(line)

    if not metric_match:
        return None

    return {
        "metric": _normalise_metric(metric_match.group(1)),
        "minimum_value": float(metric_match.group(2)),
        "scale_maximum": (
            float(metric_match.group(3))
            if metric_match.group(3)
            else None
        ),
        "priority": "unspecified",
        "threshold_type": "explicit_value",
    }


def extract_academic_requirements(
    job_document: dict[str, Any],
) -> dict[str, Any]:
    """Extract explicitly stated academic performance thresholds."""

    job_id = job_document.get("job_id")
    pages = job_document.get("pages", [])

    if not isinstance(pages, list) or not pages:
        return {
            "job_id": job_id,
            "status": "no_source_text",
            "requirements": [],
            "message": "No extracted PDF pages were available.",
        }

    requirements = []
    seen = set()

    for page in pages:
        if not isinstance(page, dict):
            continue

        page_number = page.get("page_number")
        page_text = page.get("text", "")

        if not isinstance(page_text, str):
            continue

        for raw_line in page_text.splitlines():
            line = raw_line.strip()

            if not line:
                continue

            extracted = _extract_threshold(line)

            if extracted is None:
                continue

            key = (
                extracted["metric"],
                extracted["minimum_value"],
                extracted["scale_maximum"],
                page_number,
            )

            if key in seen:
                continue

            seen.add(key)

            requirements.append({
                "category": "academic_performance",
                **extracted,
                "original_text": line,
                "evidence": {
                    "page_number": page_number,
                    "source_text": line,
                    "source_type": "job_description_pdf",
                },
            })

    if requirements:
        status = "extracted"
        message = "Explicit academic threshold(s) found."
    else:
        status = "not_specified"
        message = (
            "No explicit CGPA, GPA or percentage threshold "
            "was found in the job description."
        )

    return {
        "job_id": job_id,
        "status": status,
        "requirements": requirements,
        "message": message,
    }
