"""Deterministic contract and consistency checks for HireVerify agent outputs."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class EvaluationCheck:
    agent_name: str
    check_id: str
    check_name: str
    passed: bool
    severity: str
    message: str
    details: dict[str, Any] | None = None


def _present(value: Any) -> bool:
    return value is not None


def _check(agent, check_id, name, passed, message, details=None, severity="error"):
    return EvaluationCheck(
        agent_name=agent,
        check_id=check_id,
        check_name=name,
        passed=bool(passed),
        severity=severity,
        message=message,
        details=details or {},
    )


def evaluate_extraction_output(state: dict[str, Any]) -> list[EvaluationCheck]:
    section = state.get("extraction") or {}
    status = section.get("status")
    extractions = section.get("document_extractions") or {}
    evidence = section.get("evidence_reports") or {}
    failed_ids = section.get("failed_document_ids") or []
    skipped_ids = section.get("skipped_document_ids") or []

    return [
        _check(
            "document_extraction", "EXTR-001",
            "Extraction status is recognized",
            status in {"pending", "running", "completed", "partial", "failed"},
            f"Extraction status: {status!r}",
            {"status": status},
        ),
        _check(
            "document_extraction", "EXTR-002",
            "Completed/partial extraction has output",
            status not in {"completed", "partial"} or bool(extractions),
            "Extraction output exists for completed or partial status."
            if status not in {"completed", "partial"} or extractions
            else "Extraction is marked completed/partial but no document extraction output is present.",
            {"status": status, "extraction_count": len(extractions)},
        ),
        _check(
            "document_extraction", "EXTR-003",
            "Evidence reports are aligned with extraction IDs",
            not evidence or set(evidence).issubset(set(extractions)),
            "Evidence-report keys are aligned with extraction keys."
            if not evidence or set(evidence).issubset(set(extractions))
            else "Evidence reports contain IDs with no matching extraction.",
            {
                "extraction_ids": sorted(map(str, extractions.keys())),
                "evidence_ids": sorted(map(str, evidence.keys())),
            },
        ),
        _check(
            "document_extraction", "EXTR-004",
            "Failure and skip identifiers are distinct",
            not (set(failed_ids) & set(skipped_ids)),
            "Failed and skipped document identifiers do not overlap."
            if not (set(failed_ids) & set(skipped_ids))
            else "A document is simultaneously listed as failed and skipped.",
            {
                "failed_document_ids": failed_ids,
                "skipped_document_ids": skipped_ids,
            },
        ),
        _check(
            "document_extraction", "EXTR-005",
            "Extraction warnings are represented as a list",
            isinstance(section.get("warnings", []), list),
            "Warnings field is a list."
            if isinstance(section.get("warnings", []), list)
            else "Warnings field is not a list.",
            {"warnings_type": type(section.get("warnings", [])).__name__},
        ),
    ]


def evaluate_qualification_output(state: dict[str, Any]) -> list[EvaluationCheck]:
    section = state.get("qualification") or {}
    status = section.get("status")

    outputs = {
        "candidate_profile": section.get("candidate_profile"),
        "job_requirement_analysis": section.get("job_requirement_analysis"),
        "matching_results": section.get("matching_results"),
        "gap_analysis": section.get("gap_analysis"),
    }

    return [
        _check(
            "qualification_analysis", "QUAL-001",
            "Qualification status is recognized",
            status in {"pending", "running", "completed", "partial", "skipped", "failed"},
            f"Qualification status: {status!r}",
            {"status": status},
        ),
        _check(
            "qualification_analysis", "QUAL-002",
            "Completed qualification has core outputs",
            status not in {"completed", "partial"}
            or all(_present(v) for v in outputs.values()),
            "All core qualification outputs are present."
            if status not in {"completed", "partial"}
            or all(_present(v) for v in outputs.values())
            else "Qualification is completed/partial but one or more core outputs are missing.",
            {
                "missing_outputs": [
                    k for k, v in outputs.items() if v is None
                ],
                "status": status,
            },
        ),
        _check(
            "qualification_analysis", "QUAL-003",
            "Qualification warnings are represented as a list",
            isinstance(section.get("warnings", []), list),
            "Warnings field is a list."
            if isinstance(section.get("warnings", []), list)
            else "Warnings field is not a list.",
            {"warnings_type": type(section.get("warnings", [])).__name__},
        ),
    ]


def evaluate_verification_output(state: dict[str, Any]) -> list[EvaluationCheck]:
    section = state.get("verification") or {}
    discrepancy_section = state.get("discrepancies") or {}

    status = section.get("status")
    consistency = section.get("consistency_report")
    recommendations = section.get("review_recommendations")
    dstatus = discrepancy_section.get("status")

    warnings = section.get("warnings", [])

    return [
        _check(
            "document_verification", "VER-001",
            "Verification status is recognized",
            status in {"pending", "running", "completed", "partial", "skipped", "failed"},
            f"Verification status: {status!r}",
            {"status": status},
        ),
        _check(
            "document_verification", "VER-002",
            "Completed verification has consistency and recommendation outputs",
            status not in {"completed", "partial"}
            or (consistency is not None and recommendations is not None),
            "Consistency and recommendation outputs are present."
            if status not in {"completed", "partial"}
            or (consistency is not None and recommendations is not None)
            else "Verification is completed/partial but consistency report or recommendation output is missing.",
            {
                "consistency_report_present": consistency is not None,
                "recommendations_present": recommendations is not None,
            },
        ),
        _check(
            "document_verification", "VER-003",
            "Discrepancy state is coherent with verification",
            status not in {"completed", "partial"}
            or dstatus in {"completed", "partial", "skipped"},
            "Discrepancy status is compatible with verification status."
            if status not in {"completed", "partial"}
            or dstatus in {"completed", "partial", "skipped"}
            else "Verification completed/partial but discrepancy analysis has an incompatible status.",
            {
                "verification_status": status,
                "discrepancy_status": dstatus,
            },
        ),
        _check(
            "document_verification", "VER-004",
            "Verification warnings are represented as a list",
            isinstance(warnings, list),
            "Warnings field is a list."
            if isinstance(warnings, list)
            else "Warnings field is not a list.",
            {"warnings_type": type(warnings).__name__},
        ),
    ]


def evaluate_policy_output(state: dict[str, Any]) -> list[EvaluationCheck]:
    section = state.get("rag") or {}

    status = section.get("status")
    retrieval = section.get("retrieval_results", [])
    sources = section.get("source_references", [])
    citations = section.get("citations", [])
    answers = section.get("answers", [])
    answer = section.get("answer")
    queries = section.get("queries") or (
        [section.get("query")] if section.get("query") else []
    )
    warnings = section.get("warnings", [])

    # Avoid truth-value coercion of invalid collection types.
    collections_valid = all(
        isinstance(v, list)
        for v in (retrieval, sources, citations, answers)
    )

    citations_sources_valid = (
        isinstance(citations, list)
        and isinstance(sources, list)
        and all(isinstance(item, dict) for item in citations + sources)
    )

    return [
        _check(
            "policy_research", "POL-001",
            "Policy status is recognized",
            status in {"pending", "running", "completed", "partial", "skipped", "failed"},
            f"Policy retrieval status: {status!r}",
            {"status": status},
        ),
        _check(
            "policy_research", "POL-002",
            "Retrieval outputs use list structures",
            collections_valid,
            "Retrieval, source, citation and answer collections are lists."
            if collections_valid
            else "One or more policy output collections are not lists.",
            {
                "types": {
                    "retrieval_results": type(retrieval).__name__,
                    "source_references": type(sources).__name__,
                    "citations": type(citations).__name__,
                    "answers": type(answers).__name__,
                },
            },
        ),
        _check(
            "policy_research", "POL-003",
            "Completed policy research has a query and response context",
            status not in {"completed", "partial"}
            or (
                bool(queries)
                and (
                    bool(answers)
                    or bool(answer)
                    or bool(retrieval)
                )
            ),
            "Query and response/retrieval context are present."
            if status not in {"completed", "partial"}
            or (
                bool(queries)
                and (
                    bool(answers)
                    or bool(answer)
                    or bool(retrieval)
                )
            )
            else "Policy research is completed/partial without query or response/retrieval context.",
            {
                "query_count": len(queries),
                "answer_count": len(answers),
                "retrieval_count": len(retrieval),
            },
        ),
        _check(
            "policy_research", "POL-004",
            "Citation and source-reference collections are structurally consistent",
            citations_sources_valid,
            "Citation and source references are dictionaries."
            if citations_sources_valid
            else "Citation or source-reference collections/items are not structurally valid.",
            {
                "citation_count": len(citations)
                if isinstance(citations, list) else None,
                "source_reference_count": len(sources)
                if isinstance(sources, list) else None,
            },
        ),
        _check(
            "policy_research", "POL-005",
            "Policy warnings are represented as a list",
            isinstance(warnings, list),
            "Warnings field is a list."
            if isinstance(warnings, list)
            else "Warnings field is not a list.",
            {"warnings_type": type(warnings).__name__},
        ),
    ]


def evaluate_report_output(state: dict[str, Any]) -> list[EvaluationCheck]:
    section = state.get("report") or {}

    status = section.get("status")
    report = section.get("final_report")
    validation_errors = section.get("validation_errors") or []
    report_evaluation = section.get("evaluation")

    return [
        _check(
            "report_generation", "REP-001",
            "Report status is recognized",
            status in {"pending", "running", "completed", "partial", "skipped", "failed"},
            f"Report status: {status!r}",
            {"status": status},
        ),
        _check(
            "report_generation", "REP-002",
            "Completed report contains final report object",
            status != "completed" or report is not None,
            "Final report object is present."
            if status != "completed" or report is not None
            else "Report status is completed but final_report is missing.",
            {"status": status, "report_present": report is not None},
        ),
        _check(
            "report_generation", "REP-003",
            "Completed report has no recorded validation errors",
            status != "completed" or not validation_errors,
            "No validation errors are recorded."
            if status != "completed" or not validation_errors
            else "Report is marked completed while validation errors are recorded.",
            {"validation_errors": validation_errors},
        ),
        _check(
            "report_generation", "REP-004",
            "Report evaluation metadata is present for completed report",
            status != "completed" or report_evaluation is not None,
            "Report evaluation metadata is present."
            if status != "completed" or report_evaluation is not None
            else "Completed report has no evaluation metadata.",
            {"evaluation_present": report_evaluation is not None},
        ),
    ]


def evaluate_agent_outputs(state: dict[str, Any]) -> dict[str, Any]:
    """Evaluate agent output contracts and cross-section consistency."""

    if not isinstance(state, dict):
        state = {}

    checks: list[EvaluationCheck] = []
    checks.extend(evaluate_extraction_output(state))
    checks.extend(evaluate_qualification_output(state))
    checks.extend(evaluate_verification_output(state))
    checks.extend(evaluate_policy_output(state))
    checks.extend(evaluate_report_output(state))

    passed = sum(check.passed for check in checks)
    failed = len(checks) - passed

    by_agent: dict[str, dict[str, int | float]] = {}

    for check in checks:
        stats = by_agent.setdefault(
            check.agent_name,
            {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "pass_rate": 0.0,
            },
        )
        stats["total"] += 1
        stats["passed"] += int(check.passed)
        stats["failed"] += int(not check.passed)

    for stats in by_agent.values():
        stats["pass_rate"] = round(
            (stats["passed"] / stats["total"]) * 100,
            2,
        ) if stats["total"] else 0.0

    return {
        "total_checks": len(checks),
        "passed_checks": passed,
        "failed_checks": failed,
        "pass_rate": round((passed / len(checks)) * 100, 2) if checks else 0.0,
        "by_agent": by_agent,
        "checks": [asdict(check) for check in checks],
        "overall_passed": failed == 0,
    }