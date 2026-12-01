
from backend.app.qualification.experience_requirement_extractor import (
    extract_experience_requirements,
)


def make_document(text, job_id="JOB_TEST", page_number=1):
    return {
        "job_id": job_id,
        "pages": [{"page_number": page_number, "text": text}],
    }


def test_extracts_minimum_years_of_experience():
    result = extract_experience_requirements(make_document(
        "Minimum 2 years of experience required."
    ))

    item = result["requirements"][0]
    assert item["minimum_value"] == 2.0
    assert item["minimum_years"] == 2.0
    assert item["priority"] == "mandatory"


def test_extracts_plus_years():
    result = extract_experience_requirements(make_document(
        "3+ years of experience required."
    ))

    item = result["requirements"][0]
    assert item["minimum_value"] == 3.0
    assert item["maximum_value"] is None
    assert item["threshold_type"] == "minimum"


def test_extracts_experience_range():
    result = extract_experience_requirements(make_document(
        "1-2 years of professional experience."
    ))

    item = result["requirements"][0]
    assert item["minimum_value"] == 1.0
    assert item["maximum_value"] == 2.0
    assert item["threshold_type"] == "range"
    assert item["experience_type"] == "professional"


def test_extracts_months_and_normalizes_to_years():
    result = extract_experience_requirements(make_document(
        "Minimum 6 months of experience."
    ))

    item = result["requirements"][0]
    assert item["minimum_value"] == 6.0
    assert item["unit"] == "months"
    assert item["minimum_years"] == 0.5


def test_extracts_relevant_experience():
    result = extract_experience_requirements(make_document(
        "At least 3 years of relevant experience."
    ))

    item = result["requirements"][0]
    assert item["minimum_value"] == 3.0
    assert item["experience_type"] == "relevant"


def test_preferred_experience_section_sets_priority():
    result = extract_experience_requirements(make_document(
        "Preferred Experience\n2 years of experience."
    ))

    assert result["requirements"][0]["priority"] == "preferred"


def test_required_experience_section_sets_priority():
    result = extract_experience_requirements(make_document(
        "Required Experience\n2 years of experience."
    ))

    assert result["requirements"][0]["priority"] == "mandatory"


def test_generic_experience_section_keeps_priority_unspecified():
    result = extract_experience_requirements(make_document(
        "Experience\n2 years of experience."
    ))

    assert result["requirements"][0]["priority"] == "unspecified"


def test_does_not_extract_unrelated_numbers():
    result = extract_experience_requirements(make_document(
        "Job Information\n"
        "The team was established in 2020.\n"
        "Required Skills\nPython\n"
        "The role involves 3 major projects."
    ))

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_page_evidence_is_preserved():
    result = extract_experience_requirements(make_document(
        "Minimum 2 years of experience.",
        page_number=2,
    ))

    evidence = result["requirements"][0]["evidence"]
    assert evidence["page_number"] == 2
    assert evidence["source_text"] == "Minimum 2 years of experience."


def test_missing_pages_returns_no_source_text():
    result = extract_experience_requirements({
        "job_id": "JOB_TEST",
        "pages": [],
    })

    assert result["status"] == "no_source_text"
    assert result["requirements"] == []


def test_job_id_is_preserved():
    result = extract_experience_requirements(make_document(
        "Minimum 2 years of experience.",
        job_id="JOB099",
    ))

    assert result["job_id"] == "JOB099"
