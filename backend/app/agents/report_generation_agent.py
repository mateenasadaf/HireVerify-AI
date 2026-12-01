
"""Report-generation node for the HireVerify workflow."""

from __future__ import annotations

from typing import Any

from backend.app.agents.state import HireVerifyState
from backend.app.agents.state_updates import (
    make_workflow_error,
    make_workflow_event,
    merge_state_section,
    update_workflow_metadata,
)
from backend.app.qualification.reports.final_report_schemas import (
    FinalVerificationReport,
    JobRequirementAnalysis,
)
from backend.app.qualification.reports.report_evaluator import (
    evaluate_final_report,
)
from backend.app.qualification.reports.report_generator import (
    generate_json_report,
)

NODE_NAME = "report_generation_agent"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Safely retrieve a field from a dictionary or object."""

    return (
        obj.get(key, default)
        if isinstance(obj, dict)
        else getattr(obj, key, default)
    )


def _section(
    state: HireVerifyState,
    section: str,
    key: str,
) -> Any:
    """Retrieve a value from a state section."""

    return _get(state.get(section) or {}, key)


def _policy_references(
    rag: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Collect and deduplicate policy/source references."""

    rag = rag or {}

    items = (
        list(rag.get("citations") or [])
        + list(rag.get("source_references") or [])
    )

    output: list[dict[str, Any]] = []
    seen: set[str] = set()

    for item in items:
        if not isinstance(item, dict):
            continue

        key = repr(
            sorted(
                item.items(),
                key=lambda pair: pair[0],
            )
        )

        if key not in seen:
            seen.add(key)
            output.append(dict(item))

    return output


def _collect_warnings(
    state: HireVerifyState,
) -> list[str]:
    """Collect and deduplicate warnings across workflow sections."""

    warning_sections = (
        ("extraction", state.get("extraction") or {}),
        ("qualification", state.get("qualification") or {}),
        ("verification", state.get("verification") or {}),
        ("discrepancies", state.get("discrepancies") or {}),
        ("rag", state.get("rag") or {}),
    )

    warnings: list[str] = []

    for section_name, section in warning_sections:
        section_warnings = section.get("warnings") or []

        warnings.extend(
            f"{section_name}: {warning}"
            for warning in section_warnings
        )

    if state.get("errors"):
        warnings.append(
            "Workflow contains recorded errors; "
            "review the workflow error log."
        )

    return list(dict.fromkeys(warnings))


def report_generation_agent(
    state: HireVerifyState,
    *,
    save_json: bool = False,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """
    Build, validate, evaluate, and optionally save a final report.

    This node consolidates upstream outputs. It does not make
    automated hiring decisions.
    """

    try:
        # --------------------------------------------------
        # 1. Collect upstream outputs
        # --------------------------------------------------

        candidate_profile = _section(
            state,
            "qualification",
            "candidate_profile",
        )

        job_analysis = _section(
            state,
            "qualification",
            "job_requirement_analysis",
        )

        matching = _section(
            state,
            "qualification",
            "matching_results",
        )

        gaps = _section(
            state,
            "qualification",
            "gap_analysis",
        )

        consistency = _section(
            state,
            "verification",
            "consistency_report",
        )

        discrepancy = _section(
            state,
            "discrepancies",
            "discrepancy_result",
        )

        recommendations = _section(
            state,
            "verification",
            "review_recommendations",
        )

        # --------------------------------------------------
        # 2. Validate required inputs
        # --------------------------------------------------

        required = {
            "candidate_profile": candidate_profile,
            "job_requirement_analysis": job_analysis,
            "matching_results": matching,
            "gap_analysis": gaps,
            "consistency_report": consistency,
            "discrepancy_result": discrepancy,
            "review_recommendations": recommendations,
        }

        missing = [
            name
            for name, value in required.items()
            if value is None
        ]

        if missing:
            raise ValueError(
                "Missing required workflow outputs: "
                + ", ".join(missing)
            )

        # --------------------------------------------------
        # 3. Validate job analysis
        # --------------------------------------------------

        if not isinstance(
            job_analysis,
            JobRequirementAnalysis,
        ):
            job_analysis = (
                JobRequirementAnalysis.model_validate(
                    job_analysis
                )
            )

        # --------------------------------------------------
        # 4. Collect policy references independently
        # --------------------------------------------------

        references = _policy_references(
            state.get("rag")
        )

        # --------------------------------------------------
        # 5. Collect workflow warnings
        # --------------------------------------------------

        warnings = _collect_warnings(state)

        # --------------------------------------------------
        # 6. Construct structured report
        # --------------------------------------------------

        report = FinalVerificationReport(
            candidate_profile=candidate_profile,
            job_requirement_analysis=job_analysis,
            matching_results=matching,
            gap_analysis=gaps,
            consistency_report=consistency,
            discrepancy_result=discrepancy,
            review_recommendations=recommendations,
            policy_references=references,
            warnings=warnings,
        )

        # --------------------------------------------------
        # 7. Evaluate report
        # --------------------------------------------------

        evaluation = evaluate_final_report(report)

        if not evaluation.is_correct:
            failed_checks = [
                check.check_id
                for check in evaluation.checks
                if not check.passed
            ]

            raise ValueError(
                "Report evaluation failed: "
                + ", ".join(failed_checks)
            )

        # --------------------------------------------------
        # 8. Optionally save JSON
        # --------------------------------------------------

        saved_path = None

        if save_json:
            saved_path = str(
                generate_json_report(
                    report,
                    output_dir=output_dir,
                )
            )

        # --------------------------------------------------
        # 9. Update workflow state
        # --------------------------------------------------

        report_update = {
            "final_report": report,
            "status": "completed",
            "validation_errors": [],
            "evaluation": evaluation,
            "saved_path": saved_path,
        }

        return {
            **merge_state_section(
                state,
                "report",
                report_update,
            ),
            **update_workflow_metadata(
                state,
                current_node=NODE_NAME,
            ),
            **make_workflow_event(
                node=NODE_NAME,
                event_type="completed",
                message=(
                    "Final verification report generated "
                    "and validated."
                ),
                details={
                    "report_id": report.report_id,
                    "saved_path": saved_path,
                    "evaluation_passed": (
                        evaluation.passed_checks
                    ),
                    "evaluation_total": (
                        evaluation.total_checks
                    ),
                },
            ),
        }

    except Exception as exc:

        report_state = state.get("report") or {}

        validation_errors = list(
            report_state.get("validation_errors") or []
        )

        validation_errors.append(str(exc))

        return {
            **merge_state_section(
                state,
                "report",
                {
                    "status": "failed",
                    "validation_errors": (
                        validation_errors
                    ),
                },
            ),
            **update_workflow_metadata(
                state,
                current_node=NODE_NAME,
            ),
            **make_workflow_event(
                node=NODE_NAME,
                event_type="failed",
                message="Final report generation failed.",
                details={
                    "error": str(exc),
                },
            ),
            **make_workflow_error(
                node=NODE_NAME,
                error=exc,
                recoverable=True,
            ),
        }
