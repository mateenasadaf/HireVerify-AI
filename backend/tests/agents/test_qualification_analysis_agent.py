
from importlib import import_module
from types import SimpleNamespace

import pytest


agent = import_module(
    "backend.app.agents.qualification_analysis_agent"
)


def make_state():
    return {
        "candidate": {
            "candidate_id": "CAND0001",
            "job_id": "JOB001",
            "documents": [],
            "job_description": {},
            "input_metadata": {},
        },
        "extraction": {
            "document_extractions": {},
            "evidence_reports": {},
            "status": "completed",
            "failed_document_ids": [],
            "skipped_document_ids": [],
            "warnings": [],
        },
        "qualification": {
            "status": "pending",
            "warnings": [],
        },
        "workflow": {
            "current_node": "START",
            "status": "running",
            "human_review_required": False,
            "human_review_status": "not_required",
        },
        "events": [],
        "errors": [],
    }


def make_candidate_profile(warnings=None):
    return SimpleNamespace(
        candidate_id="CAND0001",
        candidate_name="Test Candidate",
        warnings=warnings or [],
    )


def make_matching_result():
    return SimpleNamespace(
        candidate_id="CAND0001",
        job_id="JOB001",
        requirement_matches=[],
        warnings=[],
        summary=SimpleNamespace(
            total_requirements=0,
            matched=0,
            partially_matched=0,
            not_evidenced=0,
            needs_review=0,
        ),
    )


def make_gap_analysis(review_required=False):
    return SimpleNamespace(
        warnings=[],
        summary=SimpleNamespace(
            review_required=review_required,
        ),
    )


def patch_successful_pipeline(monkeypatch, profile_warnings=None,
                              review_required=False):
    profile = make_candidate_profile(profile_warnings)
    matching_result = make_matching_result()
    gap_analysis = make_gap_analysis(review_required)

    monkeypatch.setattr(
        agent,
        "_resolve_candidate_documents",
        lambda state: ({"resume": {"data": {}}}, []),
    )

    monkeypatch.setattr(
        agent,
        "_load_job_description",
        lambda state: {
            "job_id": "JOB001",
            "pages": [
                {
                    "page_number": 1,
                    "text": "Required skills\nPython",
                }
            ],
            "job_metadata": {
                "title": "AI Engineer",
            },
        },
    )

    monkeypatch.setattr(
        agent,
        "build_candidate_profile",
        lambda **kwargs: profile,
    )

    monkeypatch.setattr(
        agent,
        "validate_candidate_profile",
        lambda *args, **kwargs: [],
    )

    monkeypatch.setattr(
        agent,
        "_extract_job_requirements",
        lambda job: (
            {"technical_skills": {"status": "extracted"}},
            {
                "is_valid": True,
                "errors": [],
                "warnings": [],
            },
            {
                "status": "separated",
                "mandatory": [],
                "preferred": [],
                "unspecified": [],
            },
            [],
        ),
    )

    monkeypatch.setattr(
        agent,
        "_run_qualification_matchers",
        lambda profile, extracted: [],
    )

    monkeypatch.setattr(
        agent,
        "build_candidate_job_matching_result",
        lambda **kwargs: matching_result,
    )

    monkeypatch.setattr(
        agent,
        "analyze_qualification_gaps",
        lambda result: gap_analysis,
    )


def test_successful_qualification_analysis(monkeypatch):
    state = make_state()

    patch_successful_pipeline(monkeypatch)

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "completed"

    assert "candidate_profile" in result["qualification"]
    assert "job_requirement_analysis" in result["qualification"]
    assert "matching_results" in result["qualification"]
    assert "gap_analysis" in result["qualification"]

    assert result["workflow"]["current_node"] == (
        "qualification_analysis_agent"
    )

    assert result["events"]


def test_missing_candidate_or_job_id_fails():
    state = make_state()
    state["candidate"]["candidate_id"] = None

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "failed"
    assert result["workflow"]["human_review_required"] is True
    assert result["errors"]


def test_candidate_profile_validation_failure(monkeypatch):
    state = make_state()

    monkeypatch.setattr(
        agent,
        "_resolve_candidate_documents",
        lambda state: ({"resume": {"data": {}}}, []),
    )

    monkeypatch.setattr(
        agent,
        "_load_job_description",
        lambda state: {
            "job_id": "JOB001",
            "pages": [{"page_number": 1, "text": "Requirements"}],
        },
    )

    monkeypatch.setattr(
        agent,
        "build_candidate_profile",
        lambda **kwargs: make_candidate_profile(),
    )

    monkeypatch.setattr(
        agent,
        "validate_candidate_profile",
        lambda *args, **kwargs: [
            "Candidate profile validation failed."
        ],
    )

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "failed"
    assert result["workflow"]["human_review_required"] is True
    assert result["errors"]


def test_requirement_validation_failure(monkeypatch):
    state = make_state()

    monkeypatch.setattr(
        agent,
        "_resolve_candidate_documents",
        lambda state: ({"resume": {"data": {}}}, []),
    )

    monkeypatch.setattr(
        agent,
        "_load_job_description",
        lambda state: {
            "job_id": "JOB001",
            "pages": [{"page_number": 1, "text": "Requirements"}],
        },
    )

    monkeypatch.setattr(
        agent,
        "build_candidate_profile",
        lambda **kwargs: make_candidate_profile(),
    )

    monkeypatch.setattr(
        agent,
        "validate_candidate_profile",
        lambda *args, **kwargs: [],
    )

    monkeypatch.setattr(
        agent,
        "_extract_job_requirements",
        lambda job: (
            {},
            {
                "is_valid": False,
                "errors": ["Invalid requirement evidence."],
                "warnings": [],
            },
            {},
            [],
        ),
    )

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "failed"
    assert result["workflow"]["human_review_required"] is True
    assert result["errors"]


def test_human_review_required_for_profile_warnings(monkeypatch):
    state = make_state()

    patch_successful_pipeline(
        monkeypatch,
        profile_warnings=["Missing source document: transcript."],
    )

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "completed"
    assert result["workflow"]["human_review_required"] is True
    assert result["workflow"]["human_review_status"] == "pending"
    assert result["workflow"]["current_node"] == (
        "qualification_analysis_agent"
    )


def test_human_review_required_for_uncertain_gap_analysis(monkeypatch):
    state = make_state()

    patch_successful_pipeline(
        monkeypatch,
        review_required=True,
    )

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "completed"
    assert result["workflow"]["human_review_required"] is True
    assert result["workflow"]["human_review_status"] == "pending"


def test_missing_job_description_fails(monkeypatch):
    state = make_state()

    monkeypatch.setattr(
        agent,
        "_resolve_candidate_documents",
        lambda state: ({"resume": {"data": {}}}, []),
    )

    monkeypatch.setattr(
        agent,
        "_load_job_description",
        lambda state: (_ for _ in ()).throw(
            FileNotFoundError("Job description not found.")
        ),
    )

    result = agent.qualification_analysis_agent(state)

    assert result["qualification"]["status"] == "failed"
    assert result["workflow"]["human_review_required"] is True
    assert result["errors"]


def test_candidate_document_conversion():
    extraction = {
        "candidate_name": "Test Candidate",
        "education": [],
    }

    document = {
        "document_id": "DOC001",
        "document_type": "resume",
        "file_name": "resume.pdf",
        "metadata": {},
    }

    result = agent._prepare_candidate_document(
        extraction=extraction,
        candidate_document=document,
        expected_candidate_id="CAND0001",
    )

    assert result["metadata"]["candidate_id"] == "CAND0001"
    assert result["metadata"]["source_file"] == "resume.pdf"
    assert result["data"]["candidate_name"] == "Test Candidate"
