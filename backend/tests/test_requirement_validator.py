
from backend.app.qualification.requirement_validator import (
    validate_job_requirements,
)


# ---------------------------------------------------------
# TEST HELPERS
# ---------------------------------------------------------

def make_requirement(
    category="technical_skill",
    priority="mandatory",
    **kwargs
):
    requirement = {
        "category": category,
        "priority": priority,
        "skill_name": "Python",
        "original_text": "Required skills: Python",
        "evidence": {
            "page_number": 1,
            "source_text": "Required skills: Python",
        },
    }

    requirement.update(kwargs)
    return requirement


def make_result(
    requirements=None,
    status="extracted",
    job_id="JOB001"
):
    return {
        "job_id": job_id,
        "status": status,
        "requirements": requirements or [],
    }


# ---------------------------------------------------------
# TEST 1: VALID SKILL REQUIREMENT
# ---------------------------------------------------------

def test_valid_skill_requirement():

    result = make_result([
        make_requirement()
    ])

    report = validate_job_requirements(result)

    assert report["is_valid"] is True
    assert report["errors"] == []


# ---------------------------------------------------------
# TEST 2: MISSING CATEGORY
# ---------------------------------------------------------

def test_missing_category():

    requirement = make_requirement()
    requirement.pop("category")

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False
    assert len(report["errors"]) > 0


# ---------------------------------------------------------
# TEST 3: MISSING SKILL NAME
# ---------------------------------------------------------

def test_missing_skill_name():

    requirement = make_requirement()
    requirement.pop("skill_name")

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 4: INVALID PRIORITY
# ---------------------------------------------------------

def test_invalid_priority():

    requirement = make_requirement(
        priority="high"
    )

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 5: MISSING EVIDENCE
# ---------------------------------------------------------

def test_missing_evidence():

    requirement = make_requirement()
    requirement.pop("evidence")

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 6: INVALID PAGE NUMBER
# ---------------------------------------------------------

def test_invalid_page_number():

    requirement = make_requirement()

    requirement["evidence"]["page_number"] = 0

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 7: MISSING SOURCE TEXT
# ---------------------------------------------------------

def test_missing_source_text():

    requirement = make_requirement()

    requirement["evidence"]["source_text"] = ""

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 8: DUPLICATE REQUIREMENTS
# ---------------------------------------------------------

def test_duplicate_requirements():

    requirement = make_requirement()

    result = make_result([
        requirement,
        requirement.copy(),
    ])

    report = validate_job_requirements(result)

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 9: EXTRACTED STATUS WITHOUT REQUIREMENTS
# ---------------------------------------------------------

def test_extracted_status_without_requirements():

    result = make_result(
        [],
        status="extracted"
    )

    report = validate_job_requirements(result)

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 10: NOT SPECIFIED WITH REQUIREMENTS
# ---------------------------------------------------------

def test_not_specified_with_requirements():

    result = make_result(
        [make_requirement()],
        status="not_specified"
    )

    report = validate_job_requirements(result)

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 11: NO SOURCE TEXT GENERATES WARNING
# ---------------------------------------------------------

def test_no_source_text_generates_warning():

    result = make_result(
        [],
        status="no_source_text"
    )

    report = validate_job_requirements(result)

    assert report["is_valid"] is True
    assert len(report["warnings"]) > 0


# ---------------------------------------------------------
# TEST 12: MISMATCHED JOB IDS
# ---------------------------------------------------------

def test_mismatched_job_ids():

    result = make_result(
        [make_requirement()],
        job_id="JOB002"
    )

    other_result = make_result(
        [],
        status="not_specified",
        job_id="JOB003"
    )

    report = validate_job_requirements(
        result,
        other_result
    )

    assert report["is_valid"] is False


# ---------------------------------------------------------
# TEST 13: VALID DEGREE REQUIREMENT
# ---------------------------------------------------------

def test_valid_degree_requirement():

    requirement = {
        "category": "degree_specialization",
        "priority": "unspecified",
        "degree_type": "B.E.",
        "degree_level": "bachelor",
        "specialization": "Computer Science",
        "original_text": "Eligible degrees: B.E. Computer Science",
        "evidence": {
            "page_number": 1,
            "source_text": "Eligible degrees: B.E. Computer Science",
        },
    }

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is True


# ---------------------------------------------------------
# TEST 14: VALID EXPERIENCE REQUIREMENT
# ---------------------------------------------------------

def test_valid_experience_requirement():

    requirement = {
        "category": "experience",
        "priority": "mandatory",
        "minimum_value": 2,
        "maximum_value": None,
        "unit": "years",
        "experience_type": "professional",
        "minimum_years": 2,
        "original_text": "Minimum 2 years of experience",
        "evidence": {
            "page_number": 1,
            "source_text": "Minimum 2 years of experience",
        },
    }

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is True


# ---------------------------------------------------------
# TEST 15: EMPTY VALIDATION BATCH
# ---------------------------------------------------------

def test_empty_validation_batch():

    report = validate_job_requirements()

    assert report["is_valid"] is True
    assert report["errors"] == []


# ---------------------------------------------------------
# TEST 16: INVALID DEGREE LEVEL
# ---------------------------------------------------------

def test_invalid_degree_level():

    requirement = {
        "category": "degree_specialization",
        "priority": "unspecified",
        "degree_type": "B.E.",
        "degree_level": "diploma",
        "specialization": "Computer Science",
        "original_text": "Eligible degree: B.E. Computer Science",
        "evidence": {
            "page_number": 1,
            "source_text": "Eligible degree: B.E. Computer Science",
        },
    }

    report = validate_job_requirements(
        make_result([requirement])
    )

    assert report["is_valid"] is False
