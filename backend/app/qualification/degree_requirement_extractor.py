
import re
from typing import Any


# Supported degree abbreviations and their normalized representations.
DEGREE_PATTERNS = [
    (
        "B.E.",
        "bachelor",
        re.compile(r"^B\s*\.?\s*E\s*\.?\s*(?:[-:]?\s*)(.*)$", re.IGNORECASE),
    ),
    (
        "B.Tech",
        "bachelor",
        re.compile(r"^B\s*\.?\s*Tech\s*\.?\s*(?:[-:]?\s*)(.*)$", re.IGNORECASE),
    ),
    (
        "B.Sc.",
        "bachelor",
        re.compile(r"^B\s*\.?\s*Sc\s*\.?\s*(?:[-:]?\s*)(.*)$", re.IGNORECASE),
    ),
    (
        "BCA",
        "bachelor",
        re.compile(r"^B\s*\.?\s*C\s*\.?\s*A\s*\.?\s*(.*)$", re.IGNORECASE),
    ),
    (
        "M.E.",
        "master",
        re.compile(r"^M\s*\.?\s*E\s*\.?\s*(?:[-:]?\s*)(.*)$", re.IGNORECASE),
    ),
    (
        "M.Tech",
        "master",
        re.compile(r"^M\s*\.?\s*Tech\s*\.?\s*(?:[-:]?\s*)(.*)$", re.IGNORECASE),
    ),
    (
        "M.Sc.",
        "master",
        re.compile(r"^M\s*\.?\s*Sc\s*\.?\s*(?:[-:]?\s*)(.*)$", re.IGNORECASE),
    ),
    (
        "MCA",
        "master",
        re.compile(r"^M\s*\.?\s*C\s*\.?\s*A\s*\.?\s*(.*)$", re.IGNORECASE),
    ),
    (
        "MBA",
        "master",
        re.compile(r"^M\s*\.?\s*B\s*\.?\s*A\s*\.?\s*(.*)$", re.IGNORECASE),
    ),
]

DEGREE_SECTION_HEADERS = {
    "eligible degree programs",
    "eligible degrees",
    "degree programs",
    "eligible qualifications",
    "degree requirements",
    "required degrees",
    "educational qualifications",
}

STOP_SECTION_HEADERS = {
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
    "education requirements",
    "educational requirements",
}


def _normalise_heading(line: str) -> str:
    """Normalize a section heading for matching."""
    return re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()


def _parse_degree_line(line: str) -> dict[str, str] | None:
    """Parse a degree abbreviation and its specialization from one line."""
    cleaned_line = line.strip()

    for normalized_type, degree_level, pattern in DEGREE_PATTERNS:
        match = pattern.fullmatch(cleaned_line)

        if not match:
            continue

        specialization = match.group(1).strip(" .:-")

        # A degree title without a specialization is still useful evidence.
        return {
            "degree_type": normalized_type,
            "degree_level": degree_level,
            "specialization": specialization or "not_specified",
            "original_text": cleaned_line,
        }

    return None


def extract_degree_requirements(
    job_document: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract eligible degree programs from an ingested job description.

    Only degree entries inside a recognized degree/qualification section
    are considered. Each extracted record retains its source page.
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
    in_degree_section = False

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

            if heading in DEGREE_SECTION_HEADERS:
                in_degree_section = True
                continue

            if heading in STOP_SECTION_HEADERS:
                in_degree_section = False
                continue

            if not in_degree_section:
                continue

            parsed = _parse_degree_line(line)

            if parsed is None:
                continue

            requirements.append({
                "category": "degree_specialization",
                "degree_type": parsed["degree_type"],
                "degree_level": parsed["degree_level"],
                "specialization": parsed["specialization"],
                "original_text": parsed["original_text"],
                "priority": "unspecified",
                "evidence": {
                    "page_number": page_number,
                    "source_text": line,
                    "source_type": "job_description_pdf",
                },
            })

    # Remove duplicate degree entries while preserving their original order.
    unique_requirements = []
    seen = set()

    for requirement in requirements:
        key = (
            requirement["degree_type"],
            requirement["specialization"].lower(),
            requirement["evidence"]["page_number"],
        )

        if key not in seen:
            seen.add(key)
            unique_requirements.append(requirement)

    if unique_requirements:
        status = "extracted"
        message = "Eligible degree program(s) extracted."
    else:
        status = "not_specified"
        message = "No eligible degree programs were found in the source text."

    return {
        "job_id": job_id,
        "status": status,
        "requirements": unique_requirements,
        "message": message,
    }
