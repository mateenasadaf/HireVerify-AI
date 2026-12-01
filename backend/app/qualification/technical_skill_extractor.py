
import re
from typing import Any


DEGREE_SECTION_HEADERS = {
    "eligible degree programs",
    "eligible degrees",
    "degree programs",
    "eligible qualifications",
}

MANDATORY_SECTION_HEADERS = {
    "required skills",
    "mandatory skills",
    "required technical skills",
    "mandatory technical skills",
    "essential skills",
    "must have skills",
}

PREFERRED_SECTION_HEADERS = {
    "preferred skills",
    "preferred technical skills",
    "desirable skills",
    "good to have skills",
    "nice to have skills",
}

OTHER_SECTION_HEADERS = {
    "job information",
    "responsibilities",
    "job responsibilities",
    "experience",
    "certifications",
    "certification requirements",
    "education requirements",
    "educational requirements",
    "education",
    "about the role",
    "about the job",
    "qualifications",
    "requirements",
    "minimum qualifications",
}

# Avoid treating generic labels or section headings as skills.
IGNORED_LINES = {
    "required skills",
    "preferred skills",
    "mandatory skills",
    "required technical skills",
    "preferred technical skills",
    "eligible degree programs",
    "eligible degrees",
    "job information",
    "responsibilities",
}


def _normalise_heading(line: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()


def _clean_skill(line: str) -> str:
    """Remove common PDF list markers and surrounding punctuation."""
    return line.strip().lstrip("•*-–— \t").strip(" \t:;,")


def _extract_section_skills(
    pages: list[dict[str, Any]],
    target_priority: str,
) -> list[dict[str, Any]]:
    """Extract skill entries only from the matching PDF section."""

    results = []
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

            if heading in {
                _normalise_heading(item)
                for item in MANDATORY_SECTION_HEADERS
            }:
                active_priority = "mandatory"
                continue

            if heading in {
                _normalise_heading(item)
                for item in PREFERRED_SECTION_HEADERS
            }:
                active_priority = "preferred"
                continue

            if heading in {
                _normalise_heading(item)
                for item in DEGREE_SECTION_HEADERS
            }:
                active_priority = None
                continue

            if heading in {
                _normalise_heading(item)
                for item in OTHER_SECTION_HEADERS
            }:
                active_priority = None
                continue

            if active_priority != target_priority:
                continue

            skill = _clean_skill(line)

            if not skill or skill.lower() in IGNORED_LINES:
                continue

            # Handle entries formatted as "Python, SQL" or
            # "Python; SQL" on a single line.
            parts = re.split(r"[,;]", skill)

            for part in parts:
                skill_name = _clean_skill(part)

                if not skill_name:
                    continue

                key = (skill_name.casefold(), page_number)

                if key in seen:
                    continue

                seen.add(key)

                results.append({
                    "category": "technical_skill",
                    "skill_name": skill_name,
                    "original_text": line,
                    "priority": target_priority,
                    "evidence": {
                        "page_number": page_number,
                        "source_text": line,
                        "source_type": "job_description_pdf",
                    },
                })

    return results


def extract_technical_skills(
    job_document: dict[str, Any],
) -> dict[str, Any]:
    """Extract mandatory and preferred skills from a job description."""

    job_id = job_document.get("job_id")
    pages = job_document.get("pages", [])

    if not isinstance(pages, list) or not pages:
        return {
            "job_id": job_id,
            "status": "no_source_text",
            "mandatory_skills": [],
            "preferred_skills": [],
            "message": "No extracted PDF pages were available.",
        }

    mandatory = _extract_section_skills(pages, "mandatory")
    preferred = _extract_section_skills(pages, "preferred")

    if mandatory or preferred:
        status = "extracted"
        message = "Technical skills extracted by requirement priority."
    else:
        status = "not_specified"
        message = "No recognized technical skill sections were found."

    return {
        "job_id": job_id,
        "status": status,
        "mandatory_skills": mandatory,
        "preferred_skills": preferred,
        "message": message,
    }
