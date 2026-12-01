
from backend.app.qualification.degree_requirement_extractor import (
    extract_degree_requirements,
)


def make_document(text, job_id="JOB_TEST", page_number=1):
    return {
        "job_id": job_id,
        "pages": [
            {
                "page_number": page_number,
                "text": text,
            }
        ],
    }


def test_extracts_be_computer_science():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nB.E. Computer Science"
    ))

    assert result["status"] == "extracted"
    assert len(result["requirements"]) == 1

    degree = result["requirements"][0]
    assert degree["degree_type"] == "B.E."
    assert degree["degree_level"] == "bachelor"
    assert degree["specialization"] == "Computer Science"


def test_extracts_btech_information_technology():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nB.Tech Information Technology"
    ))

    degree = result["requirements"][0]
    assert degree["degree_type"] == "B.Tech"
    assert degree["specialization"] == "Information Technology"


def test_extracts_bsc_computer_science():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nB.Sc. Computer Science"
    ))

    degree = result["requirements"][0]
    assert degree["degree_type"] == "B.Sc."
    assert degree["degree_level"] == "bachelor"


def test_extracts_msc_data_science():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nM.Sc. Data Science"
    ))

    degree = result["requirements"][0]
    assert degree["degree_type"] == "M.Sc."
    assert degree["degree_level"] == "master"
    assert degree["specialization"] == "Data Science"


def test_preserves_ai_ml_specialization():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\n"
        "B.E. Artificial Intelligence and Machine Learning"
    ))

    degree = result["requirements"][0]
    assert degree["specialization"] == (
        "Artificial Intelligence and Machine Learning"
    )


def test_does_not_extract_degrees_outside_degree_section():
    result = extract_degree_requirements(make_document(
        "Job Information\n"
        "B.E. Computer Science\n"
        "Required Skills\nPython"
    ))

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_stops_at_next_section():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\n"
        "B.E. Computer Science\n"
        "Required Skills\n"
        "B.Tech Information Technology"
    ))

    assert len(result["requirements"]) == 1
    assert result["requirements"][0]["specialization"] == "Computer Science"


def test_priority_is_unspecified():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nB.E. Computer Science"
    ))

    assert result["requirements"][0]["priority"] == "unspecified"


def test_preserves_page_number_and_source_text():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nB.E. Computer Science",
        page_number=2,
    ))

    evidence = result["requirements"][0]["evidence"]
    assert evidence["page_number"] == 2
    assert evidence["source_text"] == "B.E. Computer Science"


def test_extracts_multiple_degrees():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\n"
        "B.E. Computer Science\n"
        "B.Tech Information Technology\n"
        "M.Sc. Data Science"
    ))

    assert len(result["requirements"]) == 3


def test_missing_pages_returns_no_source_text():
    result = extract_degree_requirements({
        "job_id": "JOB_TEST",
        "pages": [],
    })

    assert result["status"] == "no_source_text"
    assert result["requirements"] == []


def test_job_id_is_preserved():
    result = extract_degree_requirements(make_document(
        "Eligible Degree Programs\nB.E. Computer Science",
        job_id="JOB099",
    ))

    assert result["job_id"] == "JOB099"
