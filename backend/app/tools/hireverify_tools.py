"""
Reusable tools for HireVerify AI.

These tools reuse the existing application modules and provide:
- Input validation
- Standardized tool responses
- Recoverable failure handling
- Dependency injection for testing
"""

from __future__ import annotations

from typing import Any, Optional


# ============================================================
# 1. COMMON TOOL RESPONSE HELPERS
# ============================================================

def _success(tool_name: str, data: Any, message: str = "Completed.") -> dict:
    """Return a standardized successful tool response."""

    return {
        "tool": tool_name,
        "status": "success",
        "message": message,
        "data": data,
        "error": None,
    }


def _failure(
    tool_name: str,
    error: Exception | str,
    recoverable: bool = True,
) -> dict:
    """Return a standardized failure response."""

    return {
        "tool": tool_name,
        "status": "error",
        "message": "Tool execution failed.",
        "data": None,
        "error": {
            "type": (
                type(error).__name__
                if isinstance(error, Exception)
                else "ToolError"
            ),
            "message": str(error),
            "recoverable": recoverable,
        },
    }


def _to_plain_data(value: Any) -> Any:
    """Convert common Pydantic and Python objects into plain data."""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if hasattr(value, "dict"):
        return value.dict()

    if isinstance(value, dict):
        return {
            key: _to_plain_data(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_plain_data(item) for item in value]

    if hasattr(value, "value"):
        return value.value

    return value


# ============================================================
# 2. COMMON INPUT VALIDATION
# ============================================================

VALID_DOCUMENT_TYPES = {
    "resume",
    "transcript",
    "certificate",
}


def validate_tool_inputs(
    *,
    candidate_id: Optional[str] = None,
    document_type: Optional[str] = None,
    query: Optional[str] = None,
    top_k: Optional[int] = None,
    min_similarity: Optional[float] = None,
    filters: Optional[dict] = None,
    documents: Optional[dict] = None,
) -> dict:
    """
    Validate reusable tool input parameters.

    Raises:
        TypeError: Invalid input types.
        ValueError: Invalid input values.
    """

    if candidate_id is not None:
        if not isinstance(candidate_id, str):
            raise TypeError("candidate_id must be a string.")

        if not candidate_id.strip():
            raise ValueError("candidate_id cannot be empty.")

    if document_type is not None:
        if not isinstance(document_type, str):
            raise TypeError("document_type must be a string.")

        normalized_type = document_type.strip().lower()

        if normalized_type not in VALID_DOCUMENT_TYPES:
            raise ValueError(
                f"Unsupported document_type: {document_type}. "
                f"Allowed values: {sorted(VALID_DOCUMENT_TYPES)}"
            )

    if query is not None:
        if not isinstance(query, str):
            raise TypeError("query must be a string.")

        if not query.strip():
            raise ValueError("query cannot be empty.")

    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

    if min_similarity is not None:
        if isinstance(min_similarity, bool) or not isinstance(
            min_similarity,
            (int, float),
        ):
            raise TypeError("min_similarity must be numeric.")

        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError(
                "min_similarity must be between -1 and 1."
            )

    if filters is not None:
        if not isinstance(filters, dict):
            raise TypeError("filters must be a dictionary.")

    if documents is not None:
        if not isinstance(documents, dict):
            raise TypeError("documents must be a dictionary.")

        allowed_document_keys = {
            "resume",
            "transcript",
            "certificate",
        }

        unknown_keys = set(documents) - allowed_document_keys

        if unknown_keys:
            raise ValueError(
                f"Unsupported document keys: {sorted(unknown_keys)}"
            )

    return {
        "status": "valid",
        "message": "Inputs validated successfully.",
    }


# ============================================================
# 3. DOCUMENT EXTRACTION TOOL
# ============================================================

def extract_candidate_document(
    candidate_id: str,
    document_type: str,
    *,
    extractor: Any = None,
    evidence_generator: Any = None,
    generate_evidence: bool = False,
) -> dict:
    """
    Extract structured information from an ingested candidate document.

    Uses:
        StructuredDocumentExtractor.process_document()

    Optionally:
        EvidenceGenerator.generate()
    """

    tool_name = "extract_candidate_document"

    try:
        validate_tool_inputs(
            candidate_id=candidate_id,
            document_type=document_type,
        )

        document_type = document_type.strip().lower()

        if extractor is None:
            from ..extraction.structured_extractor import (
                StructuredDocumentExtractor,
            )

            extractor = StructuredDocumentExtractor()

        extraction_result = extractor.process_document(
            candidate_id=candidate_id,
            document_type=document_type,
        )

        result = {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "extraction": _to_plain_data(extraction_result),
        }

        if generate_evidence:

            if evidence_generator is None:
                from ..extraction.evidence_generator import (
                    EvidenceGenerator,
                )

                evidence_generator = EvidenceGenerator()

            evidence_result = evidence_generator.generate(
                candidate_id=candidate_id,
                document_type=document_type,
            )

            result["evidence"] = _to_plain_data(evidence_result)

        return _success(
            tool_name,
            result,
            "Document extraction completed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 4. CANDIDATE PROFILE BUILDING TOOL
# ============================================================

def build_candidate_profile_tool(
    *,
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
    expected_candidate_id: Optional[str] = None,
    profile_builder: Any = None,
) -> dict:
    """
    Build a normalized candidate qualification profile.

    Uses the existing candidate_profile_builder.
    """

    tool_name = "build_candidate_profile"

    try:

        if profile_builder is None:
            from ..qualification.candidate_profile_builder import (
                build_candidate_profile,
            )

            profile_builder = build_candidate_profile

        profile = profile_builder(
            resume_document=resume_document,
            transcript_document=transcript_document,
            certificate_document=certificate_document,
            expected_candidate_id=expected_candidate_id,
        )

        return _success(
            tool_name,
            _to_plain_data(profile),
            "Candidate profile constructed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 5. QUALIFICATION ANALYSIS TOOL
# ============================================================

def analyze_candidate_qualification_tool(
    candidate_profile: Any,
    skill_extraction: dict,
    skill_type: str,
    *,
    matcher: Any = None,
) -> dict:
    """
    Match candidate skills against extracted job requirements.

    skill_type:
        mandatory
        preferred

    Uses the existing technical skill matcher.
    """

    tool_name = "analyze_candidate_qualification"

    try:

        if skill_type not in {"mandatory", "preferred"}:
            raise ValueError(
                "skill_type must be 'mandatory' or 'preferred'."
            )

        if not isinstance(skill_extraction, dict):
            raise TypeError(
                "skill_extraction must be a dictionary."
            )

        if matcher is None:
            from ..qualification.matching.technical_skill_matcher import (
                match_mandatory_skills,
                match_preferred_skills,
            )

            matcher = (
                match_mandatory_skills
                if skill_type == "mandatory"
                else match_preferred_skills
            )

        result = matcher(
            candidate_profile=candidate_profile,
            skill_extraction=skill_extraction,
        )

        return _success(
            tool_name,
            _to_plain_data(result),
            "Skill qualification analysis completed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 6. QUALIFICATION GAP ANALYSIS TOOL
# ============================================================

def analyze_qualification_gaps_tool(
    matching_result: Any,
    *,
    analyzer: Any = None,
) -> dict:
    """
    Analyze gaps in a candidate's qualification matching result.
    """

    tool_name = "analyze_qualification_gaps"

    try:

        if matching_result is None:
            raise ValueError(
                "matching_result cannot be None."
            )

        if analyzer is None:
            from ..qualification.matching.gap_analyzer import (
                analyze_qualification_gaps,
            )

            analyzer = analyze_qualification_gaps

        result = analyzer(matching_result)

        return _success(
            tool_name,
            _to_plain_data(result),
            "Qualification gap analysis completed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 7. MATCHING RESULT BUILDING TOOL
# ============================================================

def build_matching_result_tool(
    *,
    candidate_id: str,
    job_id: str,
    requirement_matches: list,
    candidate_name: Optional[str] = None,
    job_title: Optional[str] = None,
    warnings: Optional[list[str]] = None,
    builder: Any = None,
) -> dict:
    """
    Build a validated candidate-job matching result.
    """

    tool_name = "build_matching_result"

    try:

        if not candidate_id or not isinstance(candidate_id, str):
            raise ValueError(
                "candidate_id must be a non-empty string."
            )

        if not job_id or not isinstance(job_id, str):
            raise ValueError(
                "job_id must be a non-empty string."
            )

        if not isinstance(requirement_matches, (list, tuple)):
            raise TypeError(
                "requirement_matches must be a list or tuple."
            )

        if builder is None:
            from ..qualification.matching.matching_result_builder import (
                build_candidate_job_matching_result,
            )

            builder = build_candidate_job_matching_result

        result = builder(
            candidate_id=candidate_id,
            job_id=job_id,
            requirement_matches=requirement_matches,
            candidate_name=candidate_name,
            job_title=job_title,
            warnings=warnings,
        )

        return _success(
            tool_name,
            _to_plain_data(result),
            "Matching result constructed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 8. DOCUMENT COMPARISON TOOL
# ============================================================

def compare_candidate_documents_tool(
    *,
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
    comparator: Any = None,
) -> dict:
    """
    Compare candidate details across documents.

    Uses compare_candidate_documents().
    """

    tool_name = "compare_candidate_documents"

    try:

        if comparator is None:
            from ..qualification.consistency.consistency_verifier import (
                compare_candidate_documents,
            )

            comparator = compare_candidate_documents

        result = comparator(
            resume_document=resume_document,
            transcript_document=transcript_document,
            certificate_document=certificate_document,
        )

        return _success(
            tool_name,
            _to_plain_data(result),
            "Document comparison completed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 9. CONSISTENCY REPORT TOOL
# ============================================================

def generate_consistency_report_tool(
    *,
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
    report_builder: Any = None,
) -> dict:
    """
    Generate a candidate-level consistency report.
    """

    tool_name = "generate_consistency_report"

    try:

        if report_builder is None:
            from ..qualification.consistency.consistency_report_builder import (
                generate_consistency_report,
            )

            report_builder = generate_consistency_report

        result = report_builder(
            resume_document=resume_document,
            transcript_document=transcript_document,
            certificate_document=certificate_document,
        )

        return _success(
            tool_name,
            _to_plain_data(result),
            "Consistency report generated.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 10. DISCREPANCY DETECTION TOOL
# ============================================================

def detect_candidate_discrepancies_tool(
    consistency_report: Any,
    submitted_document_types: list[str],
    required_document_types: tuple[str, ...] = (
        "resume",
        "transcript",
        "certificate",
    ),
    *,
    detector: Any = None,
) -> dict:
    """
    Detect candidate document discrepancies.

    This tool identifies verification findings.
    It does not make hiring decisions.
    """

    tool_name = "detect_candidate_discrepancies"

    try:

        if consistency_report is None:
            raise ValueError(
                "consistency_report cannot be None."
            )

        if not isinstance(submitted_document_types, (list, tuple, set)):
            raise TypeError(
                "submitted_document_types must be a list, tuple or set."
            )

        if not isinstance(required_document_types, (list, tuple)):
            raise TypeError(
                "required_document_types must be a list or tuple."
            )

        if not required_document_types:
            raise ValueError(
                "required_document_types cannot be empty."
            )

        if detector is None:
            from ..qualification.consistency.discrepancy_detector import (
                detect_candidate_discrepancies,
            )

            detector = detect_candidate_discrepancies

        result = detector(
            consistency_report=consistency_report,
            submitted_document_types=list(
                submitted_document_types
            ),
            required_document_types=tuple(
                required_document_types
            ),
        )

        return _success(
            tool_name,
            _to_plain_data(result),
            "Discrepancy detection completed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 11. RAG POLICY RETRIEVAL TOOL
# ============================================================

def retrieve_policy_information_tool(
    query: str,
    top_k: int = 5,
    filters: Optional[dict] = None,
    min_similarity: Optional[float] = None,
    *,
    retriever: Any = None,
) -> dict:
    """
    Retrieve policy or knowledge-base information using semantic search.

    Uses the existing SemanticRetriever.
    """

    tool_name = "retrieve_policy_information"

    try:

        validate_tool_inputs(
            query=query,
            top_k=top_k,
            filters=filters,
            min_similarity=min_similarity,
        )

        if retriever is None:
            from ..rag.semantic_retriever import SemanticRetriever

            retriever = SemanticRetriever()

        result = retriever.retrieve(
            query=query,
            top_k=top_k,
            filters=filters,
            min_similarity=min_similarity,
        )

        return _success(
            tool_name,
            _to_plain_data(result),
            "Knowledge-base retrieval completed.",
        )

    except Exception as exc:
        return _failure(tool_name, exc)


# ============================================================
# 12. TOOL REGISTRY
# ============================================================

TOOL_REGISTRY = {
    "extract_candidate_document": extract_candidate_document,
    "build_candidate_profile": build_candidate_profile_tool,
    "analyze_candidate_qualification": (
        analyze_candidate_qualification_tool
    ),
    "analyze_qualification_gaps": (
        analyze_qualification_gaps_tool
    ),
    "build_matching_result": build_matching_result_tool,
    "compare_candidate_documents": (
        compare_candidate_documents_tool
    ),
    "generate_consistency_report": (
        generate_consistency_report_tool
    ),
    "detect_candidate_discrepancies": (
        detect_candidate_discrepancies_tool
    ),
    "retrieve_policy_information": (
        retrieve_policy_information_tool
    ),
}


def get_tool(tool_name: str):
    """Retrieve a registered tool by name."""

    if not isinstance(tool_name, str):
        raise TypeError("tool_name must be a string.")

    tool_name = tool_name.strip()

    if tool_name not in TOOL_REGISTRY:
        raise ValueError(
            f"Unknown tool: {tool_name}. "
            f"Available tools: {sorted(TOOL_REGISTRY)}"
        )

    return TOOL_REGISTRY[tool_name]


def list_tools() -> list[str]:
    """Return all registered tool names."""

    return sorted(TOOL_REGISTRY.keys())