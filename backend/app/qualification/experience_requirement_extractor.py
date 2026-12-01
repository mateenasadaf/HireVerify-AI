
import re
from typing import Any


EXPERIENCE_SECTION_HEADERS = {
    "experience",
    "experience requirements",
    "required experience",
    "minimum experience",
    "professional experience",
    "work experience",
    "industry experience",
    "required work experience",
}

PREFERRED_EXPERIENCE_HEADERS = {
    "preferred experience",
    "desired experience",
    "good to have experience",
}

STOP_SECTION_HEADERS = {
    "job information",
    "required skills",
    "preferred skills",
    "mandatory skills",
    "required technical skills",
    "preferred technical skills",
    "eligible degree programs",
    "eligible degrees",
    "responsibilities",
    "job responsibilities",
    "certifications",
    "certification requirements",
    "education",
    "education requirements",
    "educational requirements",
    "about the role",
    "about the job",
}

# Handles:
# 2 years of experience
# 3+ years relevant experience
# 1-2 years of professional experience
# Minimum 6 months of experience
EXPERIENCE_PATTERN = re.compile(
    r"\b"
    r"(?:(?:minimum|min\.?|at\s+least)\s+)?"
    r"(?P<low>\d+(?:\.\d+)?)"
    r"\s*"
    r"(?P<plus>\+)?"
    r"(?:\s*(?:-|to)\s*(?P<high>\d+(?:\.\d+)?))?"
    r"\s*"
    r"(?P<unit>years?|yrs?|months?)"
    r"\s*(?:of\s+)?"
    r"(?:(?P<kind>relevant|professional|work|industry)\s+)?"
    r"experience\b",
    re.IGNORECASE,
)

# Handles alternate wording:
# Experience of 2 years
# Experience: 3 years
EXPERIENCE_REVERSED_PATTERN = re.compile(
    r"\bexperience\s*(?:of|:)?\s*"
    r"(?P<low>\d+(?:\.\d+)?)"
    r"\s*(?P<plus>\+)?"
    r"(?:\s*(?:-|to)\s*(?P<high>\d+(?:\.\d+)?))?"
    r"\s*(?P<unit>years?|yrs?|months?)\b",
    re.IGNORECASE,
)

MANDATORY_CUES = (
    "required",
    "minimum",
    "must have",
    "at least",
    "mandatory",
)

PREFERRED_CUES = (
    "preferred",
    "desirable",
    "good to have",
    "ideally",
)


def _normalise_heading(line: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()


def _to_years(value: float, unit: str) -> float:
    """Convert a duration into years for consistent comparison."""
    if unit.lower().startswith("month"):
        return round(value / 12, 4)
    return value


def _get_priority(line: str, section_priority: str | None) -> str:
    lowered = line.lower()

    if any(cue in lowered for cue in PREFERRED_CUES):
        return "preferred"

    if any(cue in lowered for cue in MANDATORY_CUES):
        return "mandatory"

    if section_priority:
        return section_priority

    return "unspecified"


def _parse_experience_line(
    line: str,
    page_number: int,
    section_priority: str | None,
) -> dict[str, Any] | None:
    """Parse an explicit experience duration from a source line."""

    match = EXPERIENCE_PATTERN.search(line)

    if match is None:
        match = EXPERIENCE_REVERSED_PATTERN.search(line)

    if match is None:
        return None

    low = float(match.group("low"))
    high_text = match.group("high")
    high = float(high_text) if high_text else None
    unit = match.group("unit").lower()

    # A plus sign means the stated duration is a minimum.
    is_minimum = bool(match.group("plus")) or high is None

    kind = match.groupdict().get("kind")
    experience_type = kind.lower() if kind else "general"

    return {
        "category": "experience",
        "minimum_value": low,
        "maximum_value": high,
        "unit": unit,
        "minimum_years": _to_years(low, unit),
        "maximum_years": _to_years(high, unit) if high is not None else None,
        "experience_type": experience_type,
        "threshold_type": "minimum" if is_minimum else "range",
        "priority": _get_priority(line, section_priority),
        "original_text": line.strip(),
        "evidence": {
            "page_number": page_number,
            "source_text": line.strip(),
            "source_type": "job_description_pdf",
        },
    }


def extract_experience_requirements(
    job_document: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract explicit experience-duration requirements.

    Experience is not inferred from job titles, responsibilities or
    candidate information. Only explicit duration statements are returned.
    """
    job_id = job_document.get("job_id")
    pages = job_document.get("pages", [])

    if not isinstance(pages, list) or not pages:
        return {
            "job_id": job_id,
            "status": "no_source_text",
            "requirements": [],
            "message": "No extracted PDF pages were available.",
        }

    experience_headers = {
        _normalise_heading(item)
        for item in EXPERIENCE_SECTION_HEADERS
    }
    preferred_headers = {
        _normalise_heading(item)
        for item in PREFERRED_EXPERIENCE_HEADERS
    }
    stop_headers = {
        _normalise_heading(item)
        for item in STOP_SECTION_HEADERS
    }

    requirements = []
    seen = set()
    active_priority = None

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

            heading = _normalise_heading(line)

            if heading in preferred_headers:
                active_priority = "preferred"
                continue

            if heading in experience_headers:
                active_priority = "mandatory" if heading in {
                    "required experience",
                    "minimum experience",
                    "required work experience",
                } else None
                continue

            if heading in stop_headers:
                active_priority = None
                continue

            # Also recognize an explicit experience statement outside
            # a dedicated experience section.
            parsed = _parse_experience_line(
                line=line,
                page_number=page_number,
                section_priority=active_priority,
            )

            if parsed is None:
                continue

            key = (
                parsed["minimum_value"],
                parsed["maximum_value"],
                parsed["unit"],
                parsed["experience_type"],
                parsed["priority"],
                page_number,
            )

            if key in seen:
                continue

            seen.add(key)
            requirements.append(parsed)

    if requirements:
        status = "extracted"
        message = "Explicit experience requirement(s) extracted."
    else:
        status = "not_specified"
        message = (
            "No explicit experience-duration requirement was "
            "found in the job description."
        )

    return {
        "job_id": job_id,
        "status": status,
        "requirements": requirements,
        "message": message,
    }
