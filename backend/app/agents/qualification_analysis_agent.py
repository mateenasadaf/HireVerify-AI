
"""
HireVerify AI
Phase 5.4 - Qualification Analysis Agent

Orchestrates existing Phase 3 qualification modules:
- Candidate profile construction and validation
- Job requirement extraction and validation
- Requirement priority separation
- Requirement-level matching
- Qualification gap analysis
- Shared LangGraph state updates

This agent provides evidence-backed decision support.
It does not make hiring decisions or reject candidates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.agents.state import HireVerifyState
from backend.app.agents.state_updates import (
    make_workflow_error,
    make_workflow_event,
    merge_state_section,
    require_human_review,
)

from backend.app.qualification.candidate_profile_builder import (
    build_candidate_profile,
    validate_candidate_profile,
)
from backend.app.qualification.requirement_validator import (
    validate_job_requirements,
)
from backend.app.qualification.requirement_priority_separator import (
    separate_requirement_priorities,
)
from backend.app.qualification.reports.final_report_schemas import (
    JobRequirementAnalysis,
)
from backend.app.qualification.matching.matching_result_builder import (
    build_candidate_job_matching_result,
)
from backend.app.qualification.matching.gap_analyzer import (
    analyze_qualification_gaps,
)


NODE_NAME = "qualification_analysis_agent"

DOCUMENT_TYPES = {
    "resume",
    "transcript",
    "certificate",
}


# ============================================================
# 1. CONVERSION HELPERS
# ============================================================

def _to_plain_dict(value: Any) -> dict[str, Any]:
    """
    Convert a Pydantic model or dictionary into a plain dictionary.
    """

    if isinstance(value, dict):
        return dict(value)

    if hasattr(value, "model_dump"):
        result = value.model_dump(mode="python")
        return result if isinstance(result, dict) else {}

    if hasattr(value, "dict"):
        result = value.dict()
        return result if isinstance(result, dict) else {}

    return {}


def _enum_value(value: Any) -> str:
    """Convert an enum or string into its string value."""

    return str(getattr(value, "value", value))


def _unique_warnings(*groups: Any) -> list[str]:
    """Combine warning collections without duplicates."""

    results = []

    for group in groups:
        if not isinstance(group, (list, tuple)):
            continue

        for warning in group:
            if isinstance(warning, str) and warning.strip():
                warning = warning.strip()

                if warning not in results:
                    results.append(warning)

    return results


# ============================================================
# 2. LOAD CANDIDATE EXTRACTIONS
# ============================================================

def _prepare_candidate_document(
    extraction: Any,
    candidate_document: dict[str, Any],
    expected_candidate_id: str,
) -> dict[str, Any]:
    """
    Convert one validated extraction into the input format expected
    by build_candidate_profile():

        {
            "metadata": {...},
            "data": {...}
        }

    The original extraction content is preserved.
    """

    raw = _to_plain_dict(extraction)

    if not raw:
        raise ValueError(
            "A candidate document extraction could not be converted "
            "into a dictionary."
        )

    document_metadata = candidate_document.get("metadata", {})

    if not isinstance(document_metadata, dict):
        document_metadata = {}

    raw_metadata = raw.get("metadata", {})

    if not isinstance(raw_metadata, dict):
        raw_metadata = {}

    metadata = {
        **document_metadata,
        **raw_metadata,
    }

    # Support both enveloped extraction results and direct
    # Pydantic extraction models.
    raw_data = raw.get("data")

    if isinstance(raw_data, dict):
        data = dict(raw_data)
    else:
        data = {
            key: value
            for key, value in raw.items()
            if key != "metadata"
        }

    # The candidate ID is taken from validated workflow input when
    # document metadata does not provide it.
    metadata.setdefault(
        "candidate_id",
        expected_candidate_id,
    )

    # Retain the original filename when available.
    source_file = (
        candidate_document.get("file_name")
        or candidate_document.get("file_path")
    )

    if source_file:
        metadata.setdefault("source_file", str(source_file))

    return {
        "metadata": metadata,
        "data": data,
    }


def _resolve_candidate_documents(
    state: HireVerifyState,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """
    Resolve resume, transcript and certificate extractions.

    Extraction values are matched to the candidate document declarations
    using document_id. Document type is taken from the declared document.
    """

    candidate_state = state.get("candidate") or {}
    extraction_state = state.get("extraction") or {}

    candidate_id = candidate_state.get("candidate_id")

    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError(
            "Candidate ID is missing from the shared workflow state."
        )

    extractions = extraction_state.get("document_extractions") or {}

    if not isinstance(extractions, dict) or not extractions:
        raise ValueError(
            "No validated candidate document extractions are available."
        )

    documents = candidate_state.get("documents") or []

    if not isinstance(documents, list):
        raise ValueError(
            "Candidate documents must be provided as a list."
        )

    resolved = {}
    warnings = []

    for document in documents:
        if not isinstance(document, dict):
            continue

        document_type = str(
            document.get("document_type", "")
        ).strip().lower()

        if document_type not in DOCUMENT_TYPES:
            continue

        document_id = document.get("document_id")

        if not document_id:
            warnings.append(
                f"A {document_type} document has no document_id."
            )
            continue

        extraction = extractions.get(document_id)

        if extraction is None:
            warnings.append(
                f"No successful extraction was found for "
                f"{document_type} document {document_id}."
            )
            continue

        prepared = _prepare_candidate_document(
            extraction=extraction,
            candidate_document=document,
            expected_candidate_id=candidate_id,
        )

        if document_type in resolved:
            warnings.append(
                f"Multiple extracted {document_type} documents were "
                "found. Only the first declared document was used."
            )
            continue

        resolved[document_type] = prepared

    # If document declarations are unavailable, try identifying the
    # document type from extraction metadata.
    if not resolved and not documents:
        for document_id, extraction in extractions.items():
            raw = _to_plain_dict(extraction)
            metadata = raw.get("metadata", {})

            if not isinstance(metadata, dict):
                metadata = {}

            document_type = str(
                metadata.get("document_type", "")
            ).strip().lower()

            if document_type not in DOCUMENT_TYPES:
                continue

            prepared = _prepare_candidate_document(
                extraction=extraction,
                candidate_document={
                    "document_id": document_id,
                    "document_type": document_type,
                    "metadata": metadata,
                },
                expected_candidate_id=candidate_id,
            )

            resolved.setdefault(document_type, prepared)

    if not resolved:
        raise ValueError(
            "No usable resume, transcript or certificate extraction "
            "could be resolved for this candidate."
        )

    for document_type in sorted(DOCUMENT_TYPES):
        if document_type not in resolved:
            warnings.append(
                f"Missing source document: {document_type}."
            )

    return resolved, warnings


# ============================================================
# 3. LOAD JOB DESCRIPTION
# ============================================================

def _load_job_description(
    state: HireVerifyState,
) -> dict[str, Any]:
    """
    Load the ingested job-description JSON.

    Priority:
    1. Page-level job description already present in shared state.
    2. JSON path supplied in the shared state.
    3. Existing Phase 3.1 ingestion output directory.
    """

    candidate_state = state.get("candidate") or {}

    job_id = candidate_state.get("job_id")

    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError(
            "Job ID is missing from the shared workflow state."
        )

    job_id = job_id.strip()

    job_description = candidate_state.get("job_description") or {}

    if not isinstance(job_description, dict):
        raise ValueError(
            "Job description must be provided as a dictionary."
        )

    # Use page-level text already present in state.
    if (
        job_description.get("pages")
        and isinstance(job_description.get("pages"), list)
    ):
        loaded = dict(job_description)

    else:
        json_path = job_description.get("json_output")

        if not json_path:
            json_path = (
                Path(__file__).resolve().parents[3]
                / "data"
                / "processed"
                / "ingestion"
                / "job_descriptions"
                / f"{job_id}.json"
            )

        json_path = Path(json_path)

        if not json_path.exists():
            raise FileNotFoundError(
                "Ingested job-description JSON was not found: "
                f"{json_path}"
            )

        with open(
            json_path,
            "r",
            encoding="utf-8",
        ) as file:
            loaded = json.load(file)

    if not isinstance(loaded, dict):
        raise ValueError(
            "The loaded job description is not a JSON object."
        )

    loaded_job_id = loaded.get("job_id")

    if loaded_job_id and loaded_job_id != job_id:
        raise ValueError(
            f"Job ID mismatch: workflow expects {job_id}, "
            f"but job description contains {loaded_job_id}."
        )

    loaded["job_id"] = job_id

    pages = loaded.get("pages")

    if not isinstance(pages, list) or not pages:
        raise ValueError(
            "The job description contains no extracted page-level text. "
            "Requirement analysis cannot proceed."
        )

    return loaded


def _get_job_title(job_document: dict[str, Any]) -> str | None:
    """Read the title from existing job-description metadata."""

    metadata = job_document.get("job_metadata")

    if isinstance(metadata, dict):
        title = metadata.get("title") or metadata.get("job_title")

        if isinstance(title, str) and title.strip():
            return title.strip()

    for key in ("job_title", "title"):
        value = job_document.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


# ============================================================
# 4. EXTRACT AND VALIDATE JOB REQUIREMENTS
# ============================================================

def _extract_job_requirements(
    job_document: dict[str, Any],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    list[str],
]:
    """
    Run the existing Phase 3.2 requirement extractors.

    Returns:
        extracted_requirements
        validation_result
        priority_groups
        warnings
    """

    from backend.app.qualification.education_requirement_extractor import (
        extract_education_requirements,
    )
    from backend.app.qualification.degree_requirement_extractor import (
        extract_degree_requirements,
    )
    from backend.app.qualification.academic_requirement_extractor import (
        extract_academic_requirements,
    )
    from backend.app.qualification.certification_requirement_extractor import (
        extract_certification_requirements,
    )
    from backend.app.qualification.experience_requirement_extractor import (
        extract_experience_requirements,
    )
    from backend.app.qualification.technical_skill_extractor import (
        extract_technical_skills,
    )

    extracted = {
        "education": extract_education_requirements(job_document),
        "degree": extract_degree_requirements(job_document),
        "academic": extract_academic_requirements(job_document),
        "certification": extract_certification_requirements(job_document),
        "experience": extract_experience_requirements(job_document),
        "technical_skills": extract_technical_skills(job_document),
    }

    extraction_results = list(extracted.values())

    validation_result = validate_job_requirements(
        *extraction_results
    )

    priority_groups = separate_requirement_priorities(
        *extraction_results
    )

    warnings = _unique_warnings(
        validation_result.get("warnings"),
    )

    for category, result in extracted.items():
        if result.get("status") == "no_source_text":
            warnings.append(
                f"{category} requirements could not be evaluated "
                "because source text was unavailable."
            )

    return (
        extracted,
        validation_result,
        priority_groups,
        warnings,
    )


# ============================================================
# 5. RUN EXISTING QUALIFICATION MATCHERS
# ============================================================

def _run_qualification_matchers(
    candidate_profile: Any,
    extracted_requirements: dict[str, Any],
) -> list[Any]:
    """
    Invoke the existing Phase 3.5 matching modules.

    Each matcher retains its existing matching and evidence rules.
    """

    from backend.app.qualification.matching.education_matcher import (
        match_education_requirements,
    )
    from backend.app.qualification.matching.degree_matcher import (
        match_degree_requirements,
    )
    from backend.app.qualification.matching.academic_matcher import (
        match_academic_requirements,
    )
    from backend.app.qualification.matching.certification_matcher import (
        match_certification_requirements,
    )
    from backend.app.qualification.matching.experience_matcher import (
        match_experience_requirements,
    )
    from backend.app.qualification.matching.technical_skill_matcher import (
        match_mandatory_skills,
        match_preferred_skills,
    )

    matches = []

    matchers = [
        (
            "education",
            match_education_requirements,
        ),
        (
            "degree",
            match_degree_requirements,
        ),
        (
            "academic",
            match_academic_requirements,
        ),
        (
            "certification",
            match_certification_requirements,
        ),
        (
            "experience",
            match_experience_requirements,
        ),
    ]

    for category, matcher in matchers:
        results = matcher(
            candidate_profile,
            extracted_requirements[category],
        )

        if results:
            matches.extend(results)

    skill_extraction = extracted_requirements["technical_skills"]

    mandatory_matches = match_mandatory_skills(
        candidate_profile,
        skill_extraction,
    )

    preferred_matches = match_preferred_skills(
        candidate_profile,
        skill_extraction,
    )

    matches.extend(mandatory_matches or [])
    matches.extend(preferred_matches or [])

    return matches


# ============================================================
# 6. STATE UPDATE HELPERS
# ============================================================

def _combine_updates(*updates: dict[str, Any]) -> dict[str, Any]:
    """Combine state updates while preserving append-only lists."""

    combined = {}

    for update in updates:
        for key, value in update.items():
            if key in {"events", "errors"}:
                combined.setdefault(key, [])
                combined[key].extend(value or [])
            else:
                combined[key] = value

    return combined


def _failure_update(
    state: HireVerifyState,
    error: Exception,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Return an explicit failed qualification state."""

    warning_list = _unique_warnings(warnings)

    qualification_update = merge_state_section(
        state,
        "qualification",
        {
            "status": "failed",
            "warnings": warning_list + [str(error)],
        },
    )

    review_state = {
        **state,
        "workflow": {
            **(state.get("workflow") or {}),
            "current_node": NODE_NAME,
        },
    }

    workflow_update = require_human_review(
        review_state,
        reason=(
            "Qualification analysis could not be completed. "
            "Human review is required."
        ),
    )

    event_update = make_workflow_event(
        node=NODE_NAME,
        event_type="qualification_analysis_failed",
        message="Qualification analysis failed.",
        details={
            "error": str(error),
        },
    )

    error_update = make_workflow_error(
        node=NODE_NAME,
        error=error,
        recoverable=True,
    )

    return _combine_updates(
        qualification_update,
        workflow_update,
        event_update,
        error_update,
    )


# ============================================================
# 7. MAIN QUALIFICATION ANALYSIS NODE
# ============================================================

def qualification_analysis_agent(
    state: HireVerifyState,
) -> dict[str, Any]:
    """
    LangGraph node for Phase 5.4.

    Steps:
        1. Load candidate extractions.
        2. Build and validate candidate qualification profile.
        3. Load job description.
        4. Extract and validate job requirements.
        5. Separate requirement priorities.
        6. Invoke existing matching tools.
        7. Build matching result.
        8. Analyze qualification gaps.
        9. Update shared state and review flags.
    """

    warnings = []

    try:
        candidate_state = state.get("candidate") or {}

        candidate_id = candidate_state.get("candidate_id")
        job_id = candidate_state.get("job_id")

        if not candidate_id or not job_id:
            raise ValueError(
                "Both candidate_id and job_id are required."
            )

        # ----------------------------------------------------
        # 5.4.2 and 5.4.3 - Load candidate and job inputs
        # ----------------------------------------------------

        candidate_documents, document_warnings = (
            _resolve_candidate_documents(state)
        )

        warnings.extend(document_warnings)

        job_document = _load_job_description(state)
        job_title = _get_job_title(job_document)

        # ----------------------------------------------------
        # Build and validate candidate profile
        # ----------------------------------------------------

        candidate_profile = build_candidate_profile(
            resume_document=candidate_documents.get("resume"),
            transcript_document=candidate_documents.get("transcript"),
            certificate_document=candidate_documents.get("certificate"),
            expected_candidate_id=candidate_id,
        )

        profile_errors = validate_candidate_profile(
            candidate_profile,
            expected_candidate_id=candidate_id,
        )

        if profile_errors:
            raise ValueError(
                "Candidate profile validation failed: "
                + "; ".join(profile_errors)
            )

        warnings.extend(candidate_profile.warnings)

        # ----------------------------------------------------
        # 5.4.2 - Extract and validate job requirements
        # ----------------------------------------------------

        (
            extracted_requirements,
            requirement_validation,
            priority_groups,
            requirement_warnings,
        ) = _extract_job_requirements(job_document)

        warnings.extend(requirement_warnings)

        if not requirement_validation.get("is_valid"):
            errors = requirement_validation.get("errors", [])

            raise ValueError(
                "Job requirement validation failed: "
                + "; ".join(errors)
            )

        job_requirement_analysis = JobRequirementAnalysis(
            job_id=job_id,
            job_title=job_title,
            extracted_requirements={
                **extracted_requirements,
                "validation": requirement_validation,
                "priority_groups": priority_groups,
            },
            warnings=requirement_warnings,
        )

        # ----------------------------------------------------
        # 5.4.4 - Invoke existing matching modules
        # ----------------------------------------------------

        requirement_matches = _run_qualification_matchers(
            candidate_profile,
            extracted_requirements,
        )

        # ----------------------------------------------------
        # 5.4.7 - Build validated qualification results
        # ----------------------------------------------------

        matching_warnings = _unique_warnings(
            warnings,
            *[
                getattr(match, "warnings", [])
                for match in requirement_matches
            ],
        )

        matching_result = build_candidate_job_matching_result(
            candidate_id=candidate_id,
            job_id=job_id,
            candidate_name=candidate_profile.candidate_name,
            job_title=job_title,
            requirement_matches=requirement_matches,
            warnings=matching_warnings,
        )

        # ----------------------------------------------------
        # 5.4.5 and 5.4.6 - Gap analysis and evidence
        # ----------------------------------------------------

        gap_analysis = analyze_qualification_gaps(
            matching_result
        )

        # The existing matchers attach candidate and job source
        # references to each RequirementMatch. Preserve all of them.

        gap_warnings = getattr(gap_analysis, "warnings", [])

        warnings = _unique_warnings(
            warnings,
            matching_result.warnings,
            gap_warnings,
        )

        # ----------------------------------------------------
        # Determine whether human review is required
        # ----------------------------------------------------

        has_uncertain_matches = any(
            _enum_value(match.status) == "needs_review"
            for match in matching_result.requirement_matches
        )

        gap_summary = gap_analysis.summary

        review_required = bool(
            gap_summary.review_required
            or has_uncertain_matches
            or warnings
        )

        # Missing source documents are explicitly represented as
        # warnings by the profile builder and require review.
        review_required = review_required or bool(
            document_warnings
        )

        # ----------------------------------------------------
        # 5.4.8 - Update shared LangGraph state
        # ----------------------------------------------------

        qualification_update = merge_state_section(
            state,
            "qualification",
            {
                "candidate_profile": candidate_profile,
                "job_requirement_analysis": job_requirement_analysis,
                "matching_results": matching_result,
                "gap_analysis": gap_analysis,
                "status": "completed",
                "warnings": warnings,
            },
        )

        workflow_update = merge_state_section(
            state,
            "workflow",
            {
                "current_node": NODE_NAME,
            },
        )

        event_update = make_workflow_event(
            node=NODE_NAME,
            event_type="qualification_analysis_completed",
            message="Candidate qualification analysis completed.",
            details={
                "candidate_id": candidate_id,
                "job_id": job_id,
                "total_requirements": (
                    matching_result.summary.total_requirements
                ),
                "matched": matching_result.summary.matched,
                "partially_matched": (
                    matching_result.summary.partially_matched
                ),
                "not_evidenced": (
                    matching_result.summary.not_evidenced
                ),
                "needs_review": (
                    matching_result.summary.needs_review
                ),
                "human_review_required": review_required,
            },
        )

        updates = _combine_updates(
            qualification_update,
            workflow_update,
            event_update,
        )

        if review_required:
            review_state = {
                **state,
                "workflow": updates.get("workflow") or {},
            }

            review_update = require_human_review(
                review_state,
                reason=(
                    "Qualification analysis contains missing source "
                    "documents, warnings or uncertain requirement matches."
                ),
            )

            updates = _combine_updates(
                updates,
                review_update,
            )

            updates["workflow"]["current_node"] = NODE_NAME

        return updates

    except Exception as error:
        return _failure_update(
            state,
            error,
            warnings,
        )


# Alias for consistent naming in graph registration.
run_qualification_analysis = qualification_analysis_agent
