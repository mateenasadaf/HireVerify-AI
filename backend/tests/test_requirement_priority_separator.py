
from backend.app.qualification.requirement_priority_separator import (
    separate_requirement_priorities,
)


def test_separates_mandatory_requirements():
    result = separate_requirement_priorities({
        "job_id": "JOB001",
        "requirements": [
            {"category": "education", "priority": "mandatory"},
            {"category": "experience", "priority": "mandatory"},
        ],
    })

    assert len(result["mandatory"]) == 2
    assert result["preferred"] == []
    assert result["unspecified"] == []


def test_separates_preferred_requirements():
    result = separate_requirement_priorities({
        "job_id": "JOB001",
        "requirements": [
            {"category": "certification", "priority": "preferred"},
        ],
    })

    assert len(result["preferred"]) == 1
    assert result["mandatory"] == []


def test_keeps_unspecified_requirements():
    result = separate_requirement_priorities({
        "job_id": "JOB001",
        "requirements": [
            {"category": "degree_specialization", "priority": "unspecified"},
        ],
    })

    assert len(result["unspecified"]) == 1


def test_missing_priority_defaults_to_unspecified():
    result = separate_requirement_priorities({
        "job_id": "JOB001",
        "requirements": [
            {"category": "certification"},
        ],
    })

    assert result["unspecified"][0]["priority"] == "unspecified"


def test_invalid_priority_defaults_to_unspecified():
    result = separate_requirement_priorities({
        "job_id": "JOB001",
        "requirements": [
            {"category": "experience", "priority": "critical"},
        ],
    })

    assert result["unspecified"][0]["priority"] == "unspecified"


def test_combines_multiple_extractor_results():
    result = separate_requirement_priorities(
        {
            "job_id": "JOB001",
            "requirements": [
                {"category": "education", "priority": "unspecified"},
            ],
        },
        {
            "job_id": "JOB001",
            "mandatory_skills": [
                {"category": "technical_skill", "priority": "mandatory"},
            ],
            "preferred_skills": [
                {"category": "technical_skill", "priority": "preferred"},
            ],
        },
    )

    assert len(result["mandatory"]) == 1
    assert len(result["preferred"]) == 1
    assert len(result["unspecified"]) == 1


def test_summary_counts_are_correct():
    result = separate_requirement_priorities({
        "job_id": "JOB001",
        "requirements": [
            {"priority": "mandatory"},
            {"priority": "mandatory"},
            {"priority": "preferred"},
            {"priority": "unspecified"},
        ],
    })

    assert result["summary"] == {
        "total_requirements": 4,
        "mandatory_count": 2,
        "preferred_count": 1,
        "unspecified_count": 1,
    }


def test_job_id_is_preserved():
    result = separate_requirement_priorities({
        "job_id": "JOB099",
        "requirements": [],
    })

    assert result["job_id"] == "JOB099"


def test_original_extraction_results_are_not_modified():
    original = {
        "job_id": "JOB001",
        "requirements": [
            {"category": "education"},
        ],
    }

    separate_requirement_priorities(original)

    assert "priority" not in original["requirements"][0]


def test_empty_results_are_handled():
    result = separate_requirement_priorities()

    assert result["status"] == "separated"
    assert result["mandatory"] == []
    assert result["preferred"] == []
    assert result["unspecified"] == []
    assert result["summary"]["total_requirements"] == 0


def test_non_dictionary_results_are_ignored():
    result = separate_requirement_priorities(
        None,
        {
            "job_id": "JOB001",
            "requirements": [
                {"priority": "mandatory"},
            ],
        },
    )

    assert len(result["mandatory"]) == 1


def test_mixed_job_ids_are_not_misrepresented():
    result = separate_requirement_priorities(
        {
            "job_id": "JOB001",
            "requirements": [],
        },
        {
            "job_id": "JOB002",
            "requirements": [],
        },
    )

    assert result["job_id"] is None
