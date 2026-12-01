
from backend.app.qualification.certification_requirement_extractor import (
    extract_certification_requirements,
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


def test_extracts_mandatory_certification():
    result = extract_certification_requirements(make_document(
        "Required Certifications\nAWS Certified Solutions Architect"
    ))

    assert result["status"] == "extracted"
    assert len(result["requirements"]) == 1

    item = result["requirements"][0]
    assert item["certification_name"] == (
        "AWS Certified Solutions Architect"
    )
    assert item["priority"] == "mandatory"


def test_extracts_preferred_certification():
    result = extract_certification_requirements(make_document(
        "Preferred Certifications\nGoogle Professional Data Engineer"
    ))

    item = result["requirements"][0]
    assert item["certification_name"] == (
        "Google Professional Data Engineer"
    )
    assert item["priority"] == "preferred"


def test_general_certification_section_has_unspecified_priority():
    result = extract_certification_requirements(make_document(
        "Certifications\nMicrosoft Azure Fundamentals"
    ))

    assert result["requirements"][0]["priority"] == "unspecified"


def test_extracts_multiple_certifications():
    result = extract_certification_requirements(make_document(
        "Required Certifications\n"
        "AWS Certified Developer\n"
        "Microsoft Azure Fundamentals\n"
        "Google Cloud Professional"
    ))

    assert len(result["requirements"]) == 3


def test_keeps_mandatory_and_preferred_separate():
    result = extract_certification_requirements(make_document(
        "Required Certifications\nAWS Certified Developer\n"
        "Preferred Certifications\nGoogle Cloud Professional"
    ))

    mandatory = [
        item for item in result["requirements"]
        if item["priority"] == "mandatory"
    ]
    preferred = [
        item for item in result["requirements"]
        if item["priority"] == "preferred"
    ]

    assert len(mandatory) == 1
    assert len(preferred) == 1


def test_stops_at_next_section():
    result = extract_certification_requirements(make_document(
        "Required Certifications\nAWS Certified Developer\n"
        "Required Skills\nPython"
    ))

    assert len(result["requirements"]) == 1
    assert result["requirements"][0]["certification_name"] == (
        "AWS Certified Developer"
    )


def test_does_not_extract_technical_skills_as_certifications():
    result = extract_certification_requirements(make_document(
        "Required Skills\nPython\nSQL\nAWS\n"
        "Preferred Skills\nDocker"
    ))

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_bullet_markers_are_removed():
    result = extract_certification_requirements(make_document(
        "Required Certifications\n"
        "- AWS Certified Developer\n"
        "• Microsoft Azure Fundamentals"
    ))

    names = [
        item["certification_name"]
        for item in result["requirements"]
    ]

    assert names == [
        "AWS Certified Developer",
        "Microsoft Azure Fundamentals",
    ]


def test_duplicate_certifications_are_removed():
    result = extract_certification_requirements(make_document(
        "Required Certifications\n"
        "AWS Certified Developer\n"
        "AWS Certified Developer"
    ))

    assert len(result["requirements"]) == 1


def test_page_evidence_is_preserved():
    result = extract_certification_requirements(make_document(
        "Required Certifications\nAWS Certified Developer",
        page_number=2,
    ))

    evidence = result["requirements"][0]["evidence"]

    assert evidence["page_number"] == 2
    assert evidence["source_text"] == "AWS Certified Developer"


def test_no_certifications_returns_not_specified():
    result = extract_certification_requirements(make_document(
        "Job Information\nMachine Learning Engineer\n"
        "Required Skills\nPython"
    ))

    assert result["status"] == "not_specified"
    assert result["requirements"] == []


def test_missing_pages_returns_no_source_text():
    result = extract_certification_requirements({
        "job_id": "JOB_TEST",
        "pages": [],
    })

    assert result["status"] == "no_source_text"
    assert result["requirements"] == []


def test_job_id_is_preserved():
    result = extract_certification_requirements(make_document(
        "Required Certifications\nAWS Certified Developer",
        job_id="JOB099",
    ))

    assert result["job_id"] == "JOB099"
