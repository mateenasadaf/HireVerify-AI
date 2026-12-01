
import re
from typing import Any


# Education levels and qualification types. Degree specializations and
# individual eligible degree titles are handled separately in Task 3.2.3.
EDUCATION_LEVEL_PATTERNS = [
    ("bachelor", re.compile(
        r"\b(?:bachelor'?s?|bachelors?)\s+(?:degree|qualification)\b",
        re.IGNORECASE,
    )),
    ("undergraduate", re.compile(
        r"\bundergraduate\s+(?:degree|qualification|education)\b",
        re.IGNORECASE,
    )),
    ("master", re.compile(
        r"\b(?:master'?s?|masters?)\s+(?:degree|qualification)\b",
        re.IGNORECASE,
    )),
    ("postgraduate", re.compile(
        r"\bpostgraduate\s+(?:degree|qualification|education)\b",
        re.IGNORECASE,
    )),
    ("doctoral", re.compile(
        r"\b(?:Ph\.?D\.?|doctorate|doctoral degree)\b",
        re.IGNORECASE,
    )),
    ("associate", re.compile(
        r"\bassociate'?s?\s+degree\b",
        re.IGNORECASE,
    )),
    ("diploma", re.compile(
        r"\bdiploma\s+(?:qualification|in\s+\w+)\b",
        re.IGNORECASE,
    )),
    ("high_school", re.compile(
        r"\b(?:high school|secondary school)\s+(?:education|qualification|certificate)\b",
        re.IGNORECASE,
    )),
]

EDUCATION_SECTION_HEADERS = {
    "education",
    "education requirements",
    "educational requirements",
    "educational qualifications",
    "education qualifications",
    "minimum education",
    "minimum educational qualification",
    "academic qualifications",
    "academic requirements",
    "qualification requirements",
}

EXCLUDED_SECTION_HEADERS = {
    "eligible degree programs",
    "eligible degrees",
    "degree programs",
    "eligible qualifications",
}

NEXT_SECTION_HEADERS = {
    "job information",
    "required skills",
    "preferred skills",
    "responsibilities",
    "job responsibilities",
    "requirements",
    "experience",
    "certifications",
    "certification requirements",
    "about the role",
    "about the job",
}

MANDATORY_CUES = (
    "required",
    "must have",
    "must hold",
    "minimum",
    "mandatory",
    "need to have",
    "should have",
)

PREFERRED_CUES = (
    "preferred",
    "desirable",
    "ideally",
    "would be an advantage",
)


def _normalise_heading(line: str) -> str:
    """Normalize a possible section heading for comparison."""
    return re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()


def _get_priority(text: str, in_education_section: bool) -> str:
    """Determine requirement priority from explicit wording."""
    lowered = text.lower()

    if any(cue in lowered for cue in PREFERRED_CUES):
        return "preferred"

    if any(cue in lowered for cue in MANDATORY_CUES):
        return "mandatory"

    # A qualification listed under an explicit education-requirements
    # heading is treated as a requirement, but its priority remains
    # unspecified unless the wording explicitly establishes priority.
    if in_education_section:
        return "unspecified"

    return "unspecified"


def _extract_from_line(
    line: str,
    page_number: int,
    in_education_section: bool,
) -> list[dict[str, Any]]:
    """Extract education-level mentions from one source line."""
    results = []
    lowered = line.lower()

    has_requirement_context = any(
        cue in lowered
        for cue in MANDATORY_CUES + PREFERRED_CUES
    )

    # Outside a clearly labelled education section, require explicit
    # requirement wording to avoid treating incidental mentions as criteria.
    if not in_education_section and not has_requirement_context:
        return results

    for category, pattern in EDUCATION_LEVEL_PATTERNS:
        for match in pattern.finditer(line):
            results.append({
                "category": "education",
                "education_level": category,
                "original_text": line.strip(),
                "matched_text": match.group(0),
                "priority": _get_priority(line, in_education_section),
                "evidence": {
                    "page_number": page_number,
                    "source_text": line.strip(),
                    "source_type": "job_description_pdf",
                },
            })

    return results


def extract_education_requirements(
    job_document: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract explicit education-level requirements from an ingested
    job-description document.

    Expected input is the JSON structure produced by the existing
    job-description ingestion module.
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

    requirements = []
    in_education_section = False
    in_excluded_section = False

    for page in pages:
        if not isinstance(page, dict):
            continue

        page_number = page.get("page_number")
        page_text = page.get("text", "")

        if not isinstance(page_text, str) or not page_text.strip():
            continue

        for raw_line in page_text.splitlines():
            line = raw_line.strip()

            if not line:
                continue

            heading = _normalise_heading(line)

            if heading in EXCLUDED_SECTION_HEADERS:
                in_excluded_section = True
                in_education_section = False
                continue

            if heading in EDUCATION_SECTION_HEADERS:
                in_education_section = True
                in_excluded_section = False
                continue

            if heading in NEXT_SECTION_HEADERS:
                in_education_section = False
                in_excluded_section = False
                continue

            if in_excluded_section:
                continue

            extracted = _extract_from_line(
                line=line,
                page_number=page_number,
                in_education_section=in_education_section,
            )
            requirements.extend(extracted)

    # Avoid duplicate matches from repeated lines in the source.
    unique_requirements = []
    seen = set()

    for requirement in requirements:
        key = (
            requirement["education_level"],
            requirement["original_text"].lower(),
            requirement["evidence"]["page_number"],
        )
        if key not in seen:
            seen.add(key)
            unique_requirements.append(requirement)

    if unique_requirements:
        status = "extracted"
        message = "Explicit education-level requirement(s) found."
    else:
        status = "not_specified"
        message = (
            "The job description does not explicitly state a general "
            "education-level requirement."
        )

    return {
        "job_id": job_id,
        "status": status,
        "requirements": unique_requirements,
        "message": message,
    }
