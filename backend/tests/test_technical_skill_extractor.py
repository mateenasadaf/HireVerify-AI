
from backend.app.qualification.technical_skill_extractor import (
    extract_technical_skills,
)


def make_document(text, job_id="JOB_TEST", page_number=1):
    return {
        "job_id": job_id,
        "pages": [{"page_number": page_number, "text": text}],
    }


def test_extracts_mandatory_skills():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython\nSQL\nMachine Learning"
    ))

    names = [item["skill_name"] for item in result["mandatory_skills"]]
    assert names == ["Python", "SQL", "Machine Learning"]


def test_extracts_preferred_skills():
    result = extract_technical_skills(make_document(
        "Preferred Skills\nPyTorch\nNLP\nDeep Learning"
    ))

    names = [item["skill_name"] for item in result["preferred_skills"]]
    assert names == ["PyTorch", "NLP", "Deep Learning"]


def test_keeps_mandatory_and_preferred_separate():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython\nSQL\n"
        "Preferred Skills\nPandas\nNumPy"
    ))

    mandatory = [x["skill_name"] for x in result["mandatory_skills"]]
    preferred = [x["skill_name"] for x in result["preferred_skills"]]

    assert mandatory == ["Python", "SQL"]
    assert preferred == ["Pandas", "NumPy"]


def test_priority_is_assigned_correctly():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython\nPreferred Skills\nPyTorch"
    ))

    assert result["mandatory_skills"][0]["priority"] == "mandatory"
    assert result["preferred_skills"][0]["priority"] == "preferred"


def test_does_not_extract_eligible_degrees_as_skills():
    result = extract_technical_skills(make_document(
        "Eligible Degree Programs\n"
        "B.E. Computer Science\n"
        "B.Tech Information Technology\n"
        "Required Skills\nPython"
    ))

    assert [x["skill_name"] for x in result["mandatory_skills"]] == ["Python"]


def test_stops_at_job_information_section():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython\n"
        "Job Information\n"
        "Machine Learning Engineer"
    ))

    assert [x["skill_name"] for x in result["mandatory_skills"]] == ["Python"]


def test_comma_separated_skills_are_split():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython, SQL, Java"
    ))

    names = [item["skill_name"] for item in result["mandatory_skills"]]
    assert names == ["Python", "SQL", "Java"]


def test_bullet_markers_are_removed():
    result = extract_technical_skills(make_document(
        "Required Skills\n- Python\n• SQL"
    ))

    names = [item["skill_name"] for item in result["mandatory_skills"]]
    assert names == ["Python", "SQL"]


def test_duplicate_skills_are_removed():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython\nPython\nSQL"
    ))

    names = [item["skill_name"] for item in result["mandatory_skills"]]
    assert names == ["Python", "SQL"]


def test_page_evidence_is_preserved():
    result = extract_technical_skills(make_document(
        "Required Skills\nPython",
        page_number=2,
    ))

    evidence = result["mandatory_skills"][0]["evidence"]
    assert evidence["page_number"] == 2
    assert evidence["source_text"] == "Python"


def test_no_skill_sections_returns_not_specified():
    result = extract_technical_skills(make_document(
        "Machine Learning Engineer\nJob Information\nArtificial Intelligence"
    ))

    assert result["status"] == "not_specified"
    assert result["mandatory_skills"] == []
    assert result["preferred_skills"] == []


def test_missing_pages_returns_no_source_text():
    result = extract_technical_skills({
        "job_id": "JOB_TEST",
        "pages": [],
    })

    assert result["status"] == "no_source_text"
    assert result["mandatory_skills"] == []
    assert result["preferred_skills"] == []
