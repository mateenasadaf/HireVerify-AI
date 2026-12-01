
import pytest

from backend.app.qualification.education_requirement_extractor import (
    extract_education_requirements,
)


def make_document(text, job_id="JOB_TEST"):
    return {
        "job_id": job_id,
        "pages": [
            {
                "page_number": 1,
                "text": text,
            }
        ],
    }


def test_no_education_requirement_returns_not_specified():
    document = make_document(
        "Job Title\nMachine Learning Engineer\n\nRequired Skills\nPython\nSQL"
    )

    result = extract_education_requirements(document)

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_bachelors_requirement_is_extracted():
    document = make_document(
        "Education Requirements\n"
        "Bachelor's degree in a relevant field is required."
    )

    result = extract_education_requirements(document)

    assert result["status"] == "extracted"
    assert len(result["requirements"]) == 1
    assert result["requirements"][0]["education_level"] == "bachelor"
    assert result["requirements"][0]["priority"] == "mandatory"


def test_masters_requirement_is_extracted():
    document = make_document(
        "A Master's degree is preferred for this position."
    )

    result = extract_education_requirements(document)

    assert result["status"] == "extracted"
    assert result["requirements"][0]["education_level"] == "master"
    assert result["requirements"][0]["priority"] == "preferred"


def test_undergraduate_requirement_is_extracted():
    document = make_document(
        "Minimum undergraduate qualification required."
    )

    result = extract_education_requirements(document)

    assert result["status"] == "extracted"
    assert result["requirements"][0]["education_level"] == "undergraduate"


def test_phd_requirement_is_extracted():
    document = make_document(
        "A PhD is preferred for this research position."
    )

    result = extract_education_requirements(document)

    assert result["status"] == "extracted"
    assert result["requirements"][0]["education_level"] == "doctoral"
    assert result["requirements"][0]["priority"] == "preferred"


def test_eligible_degree_programs_are_not_extracted_here():
    document = make_document(
        "Eligible Degree Programs\n"
        "B.E. Computer Science\n"
        "B.Tech Information Technology\n"
        "M.Sc. Data Science\n"
        "\nRequired Skills\nPython"
    )

    result = extract_education_requirements(document)

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_page_number_is_preserved():
    document = {
        "job_id": "JOB_TEST",
        "pages": [
            {"page_number": 1, "text": "Job Description"},
            {
                "page_number": 2,
                "text": "Education Requirements\nBachelor's degree required.",
            },
        ],
    }

    result = extract_education_requirements(document)

    assert result["requirements"][0]["evidence"]["page_number"] == 2


def test_multiple_education_levels_are_extracted():
    document = make_document(
        "Education Requirements\n"
        "A Bachelor's degree is required.\n"
        "A Master's degree is preferred."
    )

    result = extract_education_requirements(document)

    levels = {
        item["education_level"]
        for item in result["requirements"]
    }

    assert levels == {"bachelor", "master"}


def test_missing_pages_returns_no_source_text():
    result = extract_education_requirements({
        "job_id": "JOB_TEST",
        "pages": [],
    })

    assert result["status"] == "no_source_text"
    assert result["requirements"] == []


def test_job_id_is_preserved():
    document = make_document(
        "Education Requirements\nBachelor's degree required.",
        job_id="JOB099",
    )

    result = extract_education_requirements(document)

    assert result["job_id"] == "JOB099"
