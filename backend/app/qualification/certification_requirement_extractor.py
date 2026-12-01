
import re
from typing import Any


MANDATORY_SECTION_HEADERS = {
    "required certifications",
    "mandatory certifications",
    "certification requirements",
    "required professional certifications",
}

PREFERRED_SECTION_HEADERS = {
    "preferred certifications",
    "desirable certifications",
    "good to have certifications",
}

GENERAL_SECTION_HEADERS = {
    "certifications",
    "professional certifications",
    "certification",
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
    "experience",
    "experience requirements",
    "education requirements",
    "educational requirements",
    "education",
    "requirements",
    "about the role",
    "about the job",
}


def _normalise_heading(line: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()


def _clean_certification(line: str) -> str:
    """Remove common list markers and surrounding punctuation."""
    return line.strip().lstrip("•*-–— \t").strip(" \t:;,")


def _is_non_requirement_line(line: str) -> bool:
    """Ignore empty entries and generic descriptive labels."""
    ignored = {
        "certification",
        "certifications",
        "required certifications",
        "preferred certifications",
        "mandatory certifications",
        "certification requirements",
        "professional certifications",
    }

    return not line or line.lower() in ignored


def extract_certification_requirements(
    job_document: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract certification requirements from an ingested job description.

    Certifications are extracted only from recognized certification
    sections. The extractor does not infer certifications from technical
    skills or external metadata.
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

    mandatory_headers = {
        _normalise_heading(item)
        for item in MANDATORY_SECTION_HEADERS
    }
    preferred_headers = {
        _normalise_heading(item)
        for item in PREFERRED_SECTION_HEADERS
    }
    general_headers = {
        _normalise_heading(item)
        for item in GENERAL_SECTION_HEADERS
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

            if heading in mandatory_headers:
                active_priority = "mandatory"
                continue

            if heading in preferred_headers:
                active_priority = "preferred"
                continue

            if heading in general_headers:
                active_priority = "unspecified"
                continue

            if heading in stop_headers:
                active_priority = None
                continue

            if active_priority is None:
                continue

            certification_name = _clean_certification(line)

            if _is_non_requirement_line(certification_name):
                continue

            key = (
                certification_name.casefold(),
                active_priority,
                page_number,
            )

            if key in seen:
                continue

            seen.add(key)

            requirements.append({
                "category": "certification",
                "certification_name": certification_name,
                "original_text": line,
                "priority": active_priority,
                "evidence": {
                    "page_number": page_number,
                    "source_text": line,
                    "source_type": "job_description_pdf",
                },
            })

    if requirements:
        status = "extracted"
        message = "Certification requirement(s) extracted."
    else:
        status = "not_specified"
        message = (
            "No certification requirements were explicitly listed "
            "in the job description."
        )

    return {
        "job_id": job_id,
        "status": status,
        "requirements": requirements,
        "message": message,
    }
