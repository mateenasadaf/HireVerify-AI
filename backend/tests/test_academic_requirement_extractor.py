
from backend.app.qualification.academic_requirement_extractor import (
    extract_academic_requirements,
)


def make_document(text, job_id="JOB_TEST", page_number=1):
    return {
        "job_id": job_id,
        "pages": [{"page_number": page_number, "text": text}],
    }


def test_minimum_cgpa_is_extracted():
    result = extract_academic_requirements(make_document(
        "Minimum CGPA of 7.5 is required."
    ))

    item = result["requirements"][0]
    assert item["metric"] == "CGPA"
    assert item["minimum_value"] == 7.5
    assert item["priority"] == "mandatory"


def test_minimum_gpa_with_scale_is_extracted():
    result = extract_academic_requirements(make_document(
        "Minimum GPA: 3.0/4.0"
    ))

    item = result["requirements"][0]
    assert item["metric"] == "GPA"
    assert item["minimum_value"] == 3.0
    assert item["scale_maximum"] == 4.0


def test_minimum_percentage_is_extracted():
    result = extract_academic_requirements(make_document(
        "At least 70% academic score is required."
    ))

    item = result["requirements"][0]
    assert item["metric"] == "percentage"
    assert item["minimum_value"] == 70.0


def test_percentage_wording_is_extracted():
    result = extract_academic_requirements(make_document(
        "Minimum 75 percent marks."
    ))

    assert result["requirements"][0]["metric"] == "percentage"
    assert result["requirements"][0]["minimum_value"] == 75.0


def test_explicit_cgpa_value_without_minimum_cue():
    result = extract_academic_requirements(make_document(
        "CGPA: 8.0"
    ))

    item = result["requirements"][0]
    assert item["metric"] == "CGPA"
    assert item["minimum_value"] == 8.0
    assert item["priority"] == "unspecified"


def test_no_academic_threshold_returns_not_specified():
    result = extract_academic_requirements(make_document(
        "Required Skills\nPython\nSQL\nMachine Learning"
    ))

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_does_not_extract_a_number_without_academic_metric():
    result = extract_academic_requirements(make_document(
        "Minimum 3 years of experience required."
    ))

    assert result["requirements"] == []


def test_page_evidence_is_preserved():
    result = extract_academic_requirements(make_document(
        "Minimum CGPA of 7.5",
        page_number=2,
    ))

    evidence = result["requirements"][0]["evidence"]
    assert evidence["page_number"] == 2
    assert evidence["source_text"] == "Minimum CGPA of 7.5"


def test_job_id_is_preserved():
    result = extract_academic_requirements(make_document(
        "Minimum CGPA of 7.5",
        job_id="JOB099",
    ))

    assert result["job_id"] == "JOB099"


def test_missing_pages_returns_no_source_text():
    result = extract_academic_requirements({
        "job_id": "JOB_TEST",
        "pages": [],
    })

    assert result["status"] == "no_source_text"
    assert result["requirements"] == []
