
import pytest
from pydantic import ValidationError
from pydantic import ValidationError

from backend.app.qualification.reports.report_evaluator import (
    FinalReportEvaluation,
    evaluate_final_report,
)
from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedEducation,
    NormalizationStatus,
    SourceOrigin,
)
from backend.app.qualification.reports.report_generator import (
    generate_json_report,
    load_json_report,
)
from backend.app.qualification.matching.matching_schemas import (
    CandidateJobMatchingResult,
    MatchingSummary,
    RequirementMatch,
    RequirementCategory,
    RequirementPriority,
    MatchStatus,
)

from backend.app.qualification.matching.gap_analysis_schemas import (
    QualificationGapAnalysis,
    GapAnalysisSummary,
    PriorityGapBreakdown,
)

from backend.app.qualification.consistency.consistency_schemas import (
    CandidateConsistencyReport,
    ConsistencyReportSummary,
    ConsistencyStatus,
    FieldConsistencyResult,
    ComparedValue,
)

from backend.app.qualification.consistency.discrepancy_schemas import (
    DiscrepancyDetectionResult,
)

from backend.app.qualification.verification.review_recommender import (
    ReviewRecommendationResult,
)

from backend.app.qualification.reports.final_report_schemas import (
    FinalVerificationReport,
    JobRequirementAnalysis,
)


def build_report():
    """Build a report using valid existing Pydantic model instances."""

    candidate_id = "CAND0001"
    candidate_name = "Rohan Sharma"
    job_id = "JOB001"
    job_title = "AI Engineer"

    resume_source = SourceOrigin(
        document_type="resume",
        field_path="education[0].degree",
        source_file="CAND0001_resume.pdf",
        page_number=1,
        source_text="Bachelor of Engineering in Computer Science",
    )

    education = NormalizedEducation(
        original_degree="Bachelor of Engineering",
        normalized_degree="B.E.",
        degree_level="bachelor",
        degree_status=NormalizationStatus.NORMALIZED,
        original_specialization="Computer Science",
        normalized_specialization="Computer Science",
        specialization_status=NormalizationStatus.NORMALIZED,
        institution="Example Institute of Technology",
        graduation_year=2026,
        sources=[resume_source],
    )

    candidate_profile = CandidateQualificationProfile(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        education=[education],
        source_document_types=["resume", "transcript", "certificate"],
    )

    requirement_match = RequirementMatch(
        requirement_id="REQ001",
        category=RequirementCategory.MANDATORY_SKILL,
        requirement_text="Python",
        normalized_requirement="python",
        priority=RequirementPriority.MANDATORY,
        status=MatchStatus.MATCHED,
        matched_candidate_values=["Python"],
        candidate_sources=[resume_source],
        explanation="Python is present in the candidate's resume.",
        matching_method="exact",
    )

    matching_results = CandidateJobMatchingResult(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        job_id=job_id,
        job_title=job_title,
        requirement_matches=[requirement_match],
        summary=MatchingSummary(
            total_requirements=1,
            matched=1,
            partially_matched=0,
            not_evidenced=0,
            needs_review=0,
        ),
    )

    gap_analysis = QualificationGapAnalysis(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        job_id=job_id,
        job_title=job_title,
        total_requirements=1,
        matched_requirements=[requirement_match],
        partially_matched_requirements=[],
        unsupported_requirements=[],
        cannot_assess_requirements=[],
        mandatory_gaps=PriorityGapBreakdown(),
        preferred_gaps=PriorityGapBreakdown(),
        unspecified_priority_gaps=PriorityGapBreakdown(),
        summary=GapAnalysisSummary(
            total_requirements=1,
            matched_count=1,
            partially_matched_count=0,
            unsupported_count=0,
            cannot_assess_count=0,
            total_gaps=0,
            mandatory_gap_count=0,
            preferred_gap_count=0,
            unspecified_priority_gap_count=0,
            review_required=False,
            summary_text="All evaluated requirements are matched.",
            recommendations=[],
        ),
    )

    consistency_report = CandidateConsistencyReport(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        field_results={
            "candidate_name": FieldConsistencyResult(
                field_name="candidate_name",
                status=ConsistencyStatus.CONSISTENT,
                compared_values=[
                    ComparedValue(
                        document_type="resume",
                        value=candidate_name,
                        source=SourceOrigin(
                            document_type="resume",
                            field_path="candidate_name",
                            source_file="CAND0001_resume.pdf",
                            page_number=1,
                            source_text=candidate_name,
                        ),
                    ),
                    ComparedValue(
                        document_type="transcript",
                        value=candidate_name,
                        source=SourceOrigin(
                            document_type="transcript",
                            field_path="candidate_name",
                            source_file="CAND0001_transcript.pdf",
                            page_number=1,
                            source_text=candidate_name,
                        ),
                    ),
                ],
                explanation="Candidate names are consistent.",
            )
        },
        summary=ConsistencyReportSummary(
            total_fields=1,
            consistent_count=1,
            inconsistent_count=0,
            not_assessed_count=0,
            needs_review_count=0,
        ),
        overall_status=ConsistencyStatus.CONSISTENT,
    )

    discrepancy_result = DiscrepancyDetectionResult(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        discrepancies=[],
        total_discrepancies=0,
        mismatch_count=0,
        missing_document_count=0,
        insufficient_evidence_count=0,
        warnings=[],
    )

    review_recommendations = ReviewRecommendationResult.from_recommendations(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        recommendations=[],
    )

    return FinalVerificationReport(
        candidate_profile=candidate_profile,

        job_requirement_analysis=JobRequirementAnalysis(
            job_id=job_id,
            job_title=job_title,
            extracted_requirements={
                "education": [],
                "degree": [],
                "academic": [],
                "mandatory_skills": [
                    {"skill": "Python"}
                ],
                "preferred_skills": [],
                "certifications": [],
                "experience": [],
            },
        ),

        matching_results=matching_results,
        gap_analysis=gap_analysis,
        consistency_report=consistency_report,
        discrepancy_result=discrepancy_result,
        review_recommendations=review_recommendations,
    )


def test_report_generates_report_id():
    report = build_report()

    assert report.report_id.startswith("RPT-")
    assert len(report.report_id) == 16


def test_report_generates_timestamp():
    report = build_report()

    assert report.generated_at is not None
    assert report.generated_at.tzinfo is not None


def test_report_has_schema_version():
    report = build_report()

    assert report.schema_version == "1.0"


def test_candidate_profile_is_preserved():
    report = build_report()

    assert isinstance(
        report.candidate_profile,
        CandidateQualificationProfile,
    )

    assert report.candidate_profile.candidate_id == "CAND0001"
    assert report.candidate_profile.candidate_name == "Rohan Sharma"

    assert len(report.candidate_profile.education) == 1
    assert (
        report.candidate_profile.education[0].normalized_degree
        == "B.E."
    )


def test_candidate_profile_preserves_source_evidence():
    report = build_report()

    source = report.candidate_profile.education[0].sources[0]

    assert source.document_type == "resume"
    assert source.source_file == "CAND0001_resume.pdf"
    assert source.page_number == 1
    assert source.field_path == "education[0].degree"


def test_job_requirement_analysis_preserves_extracted_data():
    report = build_report()

    assert report.job_requirement_analysis.job_id == "JOB001"
    assert report.job_requirement_analysis.job_title == "AI Engineer"

    assert (
        report.job_requirement_analysis.extracted_requirements[
            "mandatory_skills"
        ][0]["skill"]
        == "Python"
    )


def test_matching_results_preserve_requirement_evidence():
    report = build_report()

    match = report.matching_results.requirement_matches[0]

    assert match.requirement_id == "REQ001"
    assert match.status == MatchStatus.MATCHED
    assert match.matched_candidate_values == ["Python"]
    assert match.candidate_sources[0].source_file == "CAND0001_resume.pdf"
    assert report.matching_results.summary.matched == 1


def test_gap_analysis_preserves_requirement_outcomes():
    report = build_report()

    assert report.gap_analysis.total_requirements == 1
    assert len(report.gap_analysis.matched_requirements) == 1
    assert report.gap_analysis.summary.matched_count == 1
    assert report.gap_analysis.summary.total_gaps == 0


def test_consistency_report_preserves_comparison_evidence():
    report = build_report()

    result = report.consistency_report.field_results["candidate_name"]

    assert result.status == ConsistencyStatus.CONSISTENT
    assert len(result.compared_values) == 2
    assert result.compared_values[0].source.source_file == (
        "CAND0001_resume.pdf"
    )


def test_discrepancy_and_review_sections_are_present():
    report = build_report()

    assert isinstance(
        report.discrepancy_result,
        DiscrepancyDetectionResult,
    )

    assert report.discrepancy_result.total_discrepancies == 0

    assert isinstance(
        report.review_recommendations,
        ReviewRecommendationResult,
    )


def test_report_serializes_to_json_compatible_dictionary():
    report = build_report()

    data = report.model_dump(mode="json")

    assert data["candidate_profile"]["candidate_id"] == "CAND0001"
    assert data["job_requirement_analysis"]["job_id"] == "JOB001"
    assert data["matching_results"]["summary"]["matched"] == 1
    assert data["gap_analysis"]["summary"]["matched_count"] == 1
    assert data["consistency_report"]["overall_status"] == "consistent"
    assert data["schema_version"] == "1.0"
    assert "discrepancy_result" in data
    assert "review_recommendations" in data


def test_report_rejects_unexpected_fields():
    report_data = build_report().model_dump()

    report_data["hiring_decision"] = "rejected"

    with pytest.raises(ValidationError):
        FinalVerificationReport.model_validate(report_data)


def test_job_requirement_analysis_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        JobRequirementAnalysis(
            job_id="JOB001",
            unknown_field="unexpected",
        )


def test_report_rejects_candidate_id_mismatch():
    report_data = build_report().model_dump()

    report_data["matching_results"]["candidate_id"] = "CAND0002"

    with pytest.raises(ValidationError, match="Candidate IDs"):
        FinalVerificationReport.model_validate(report_data)


def test_report_rejects_job_id_mismatch():
    report_data = build_report().model_dump()

    report_data["gap_analysis"]["job_id"] = "JOB002"

    with pytest.raises(ValidationError, match="Job IDs"):
        FinalVerificationReport.model_validate(report_data)


def test_report_warnings_default_to_empty_list():
    report = build_report()

    assert report.warnings == []

import json

import pytest


def test_generate_json_report_creates_file(tmp_path):
    report = build_report()

    report_path = generate_json_report(
        report=report,
        output_dir=tmp_path,
    )

    assert report_path.exists()
    assert report_path.is_file()
    assert report_path.suffix == ".json"
    assert report_path.parent == tmp_path


def test_generate_json_report_contains_all_sections(tmp_path):
    report = build_report()

    report_path = generate_json_report(
        report=report,
        output_dir=tmp_path,
    )

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    expected_sections = [
        "report_id",
        "schema_version",
        "generated_at",
        "candidate_profile",
        "job_requirement_analysis",
        "matching_results",
        "gap_analysis",
        "consistency_report",
        "discrepancy_result",
        "review_recommendations",
        "warnings",
    ]

    for section in expected_sections:
        assert section in data


def test_generate_json_report_preserves_report_data(tmp_path):
    report = build_report()

    report_path = generate_json_report(
        report=report,
        output_dir=tmp_path,
    )

    loaded_report = load_json_report(report_path)

    assert (
        loaded_report.model_dump(mode="json")
        == report.model_dump(mode="json")
    )


def test_generate_json_report_uses_custom_filename(tmp_path):
    report = build_report()

    report_path = generate_json_report(
        report=report,
        output_dir=tmp_path,
        filename="candidate_verification.json",
    )

    assert report_path.name == "candidate_verification.json"
    assert report_path.exists()


def test_generate_json_report_rejects_invalid_filename(tmp_path):
    report = build_report()

    with pytest.raises(ValueError):
        generate_json_report(
            report=report,
            output_dir=tmp_path,
            filename="../invalid.json",
        )


def test_generate_json_report_rejects_non_json_filename(tmp_path):
    report = build_report()

    with pytest.raises(ValueError):
        generate_json_report(
            report=report,
            output_dir=tmp_path,
            filename="report.txt",
        )


def test_load_json_report_rejects_missing_file(tmp_path):
    missing_path = tmp_path / "missing_report.json"

    with pytest.raises(FileNotFoundError):
        load_json_report(missing_path)


def test_load_json_report_rejects_invalid_json(tmp_path):
    invalid_path = tmp_path / "invalid_report.json"
    invalid_path.write_text(
        "{ invalid json }",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_json_report(invalid_path)


def test_generate_json_report_creates_output_directory(tmp_path):
    report = build_report()
    nested_directory = tmp_path / "reports" / "candidates"

    report_path = generate_json_report(
        report=report,
        output_dir=nested_directory,
    )

    assert nested_directory.exists()
    assert report_path.exists()

def test_evaluate_final_report_all_checks_pass():
    report = build_report()

    result = evaluate_final_report(report)

    assert isinstance(result, FinalReportEvaluation)
    assert result.report_id == report.report_id
    assert result.total_checks == 10
    assert result.passed_checks == 10
    assert result.failed_checks == 0
    assert result.is_correct is True

    assert all(check.passed for check in result.checks)


def test_evaluation_contains_all_expected_checks():
    report = build_report()

    result = evaluate_final_report(report)

    check_ids = {check.check_id for check in result.checks}

    assert check_ids == {
        "report_metadata",
        "candidate_identity",
        "job_identity",
        "matching_summary",
        "gap_analysis_coverage",
        "consistency_summary",
        "discrepancy_summary",
        "review_recommendation_summary",
        "json_round_trip",
        "evidence_reference_preservation",
    }


def test_evaluate_final_report_accepts_valid_dictionary():
    report = build_report()
    report_data = report.model_dump(mode="json")

    result = evaluate_final_report(report_data)

    assert result.is_correct is True
    assert result.failed_checks == 0


def test_evaluate_final_report_rejects_incomplete_dictionary():
    report = build_report()
    report_data = report.model_dump(mode="json")

    report_data.pop("matching_results")

    with pytest.raises(ValidationError):
        evaluate_final_report(report_data)


def test_evaluation_schema_rejects_incorrect_check_counts():
    with pytest.raises(ValidationError):
        FinalReportEvaluation(
            report_id="RPT-TEST",
            total_checks=2,
            passed_checks=2,
            failed_checks=0,
            is_correct=True,
            checks=[
                {
                    "check_id": "check_1",
                    "passed": True,
                    "message": "Passed",
                }
            ],
        )


def test_evaluation_schema_rejects_incorrect_correctness_status():
    with pytest.raises(ValidationError):
        FinalReportEvaluation(
            report_id="RPT-TEST",
            total_checks=1,
            passed_checks=0,
            failed_checks=1,
            is_correct=True,
            checks=[
                {
                    "check_id": "check_1",
                    "passed": False,
                    "message": "Failed",
                }
            ],
        )


def test_evaluation_does_not_make_hiring_decisions():
    report = build_report()

    result = evaluate_final_report(report)

    assert not hasattr(result, "hiring_decision")
    assert not hasattr(result, "candidate_rejected")
