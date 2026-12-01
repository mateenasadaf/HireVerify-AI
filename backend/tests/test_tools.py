from backend.app.tools.hireverify_tools import (
    validate_tool_inputs,
    extract_candidate_document,
    build_candidate_profile_tool,
    analyze_candidate_qualification_tool,
    analyze_qualification_gaps_tool,
    build_matching_result_tool,
    compare_candidate_documents_tool,
    generate_consistency_report_tool,
    detect_candidate_discrepancies_tool,
    retrieve_policy_information_tool,
    list_tools,
    get_tool,
)


# ============================================================
# VALIDATION TESTS
# ============================================================

def test_valid_inputs():
    result = validate_tool_inputs(
        candidate_id="CAND0001",
        document_type="resume",
        query="degree requirements",
        top_k=5,
        min_similarity=0.5,
        filters={"document_type": "policy"},
    )

    assert result["status"] == "valid"


def test_invalid_document_type():
    try:
        validate_tool_inputs(
            document_type="unknown"
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError."
        )


def test_empty_candidate_id():
    try:
        validate_tool_inputs(
            candidate_id=""
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError."
        )


def test_invalid_top_k():
    try:
        validate_tool_inputs(
            top_k=0
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError."
        )


def test_boolean_top_k_rejected():
    try:
        validate_tool_inputs(
            top_k=True
        )
    except TypeError:
        pass
    else:
        raise AssertionError(
            "Expected TypeError."
        )


def test_invalid_similarity():
    try:
        validate_tool_inputs(
            min_similarity=2
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError."
        )


def test_invalid_filters():
    try:
        validate_tool_inputs(
            filters="invalid"
        )
    except TypeError:
        pass
    else:
        raise AssertionError(
            "Expected TypeError."
        )


# ============================================================
# EXTRACTION TOOL
# ============================================================

class FakeExtractor:

    def process_document(
        self,
        candidate_id,
        document_type,
    ):
        return {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "name": "Test Candidate",
        }


def test_extraction_tool_success():

    result = extract_candidate_document(
        candidate_id="CAND0001",
        document_type="resume",
        extractor=FakeExtractor(),
    )

    assert result["status"] == "success"

    assert result["data"]["candidate_id"] == (
        "CAND0001"
    )


def test_extraction_tool_invalid_type():

    result = extract_candidate_document(
        candidate_id="CAND0001",
        document_type="invalid",
        extractor=FakeExtractor(),
    )

    assert result["status"] == "error"


# ============================================================
# PROFILE BUILDER
# ============================================================

def fake_profile_builder(
    resume_document=None,
    transcript_document=None,
    certificate_document=None,
    expected_candidate_id=None,
):
    return {
        "candidate_id": expected_candidate_id,
        "profile": "fake",
    }


def test_profile_builder_tool():

    result = build_candidate_profile_tool(
        expected_candidate_id="CAND0001",
        profile_builder=fake_profile_builder,
    )

    assert result["status"] == "success"

    assert result["data"]["candidate_id"] == (
        "CAND0001"
    )


# ============================================================
# QUALIFICATION MATCHING
# ============================================================

def fake_matcher(
    candidate_profile,
    skill_extraction,
):
    return {
        "matched": 2,
        "unmatched": 1,
    }


def test_qualification_matching_tool():

    result = analyze_candidate_qualification_tool(
        candidate_profile={"candidate": "test"},
        skill_extraction={"skills": ["Python"]},
        skill_type="mandatory",
        matcher=fake_matcher,
    )

    assert result["status"] == "success"

    assert result["data"]["matched"] == 2


def test_invalid_skill_type():

    result = analyze_candidate_qualification_tool(
        candidate_profile={},
        skill_extraction={},
        skill_type="invalid",
        matcher=fake_matcher,
    )

    assert result["status"] == "error"


# ============================================================
# GAP ANALYSIS
# ============================================================

def fake_gap_analyzer(matching_result):
    return {
        "gaps": 2,
        "summary": "test",
    }


def test_gap_analysis_tool():

    result = analyze_qualification_gaps_tool(
        matching_result={"matches": []},
        analyzer=fake_gap_analyzer,
    )

    assert result["status"] == "success"

    assert result["data"]["gaps"] == 2


# ============================================================
# MATCHING RESULT BUILDER
# ============================================================

def fake_matching_builder(**kwargs):
    return {
        "candidate_id": kwargs["candidate_id"],
        "job_id": kwargs["job_id"],
    }


def test_matching_result_tool():

    result = build_matching_result_tool(
        candidate_id="CAND0001",
        job_id="JOB0001",
        requirement_matches=[],
        builder=fake_matching_builder,
    )

    assert result["status"] == "success"

    assert result["data"]["job_id"] == (
        "JOB0001"
    )


# ============================================================
# DOCUMENT COMPARISON
# ============================================================

def fake_comparator(**kwargs):
    return {
        "status": "consistent",
        "fields": {},
    }


def test_document_comparison_tool():

    result = compare_candidate_documents_tool(
        resume_document={"name": "A"},
        transcript_document={"name": "A"},
        comparator=fake_comparator,
    )

    assert result["status"] == "success"


# ============================================================
# CONSISTENCY REPORT
# ============================================================

def fake_report_builder(**kwargs):
    return {
        "candidate_id": "CAND0001",
        "status": "consistent",
    }


def test_consistency_report_tool():

    result = generate_consistency_report_tool(
        resume_document={},
        report_builder=fake_report_builder,
    )

    assert result["status"] == "success"


# ============================================================
# DISCREPANCY DETECTION
# ============================================================

def fake_discrepancy_detector(**kwargs):
    return {
        "discrepancies": [],
        "count": 0,
    }


def test_discrepancy_detection_tool():

    result = detect_candidate_discrepancies_tool(
        consistency_report={},
        submitted_document_types=[
            "resume",
            "transcript",
        ],
        detector=fake_discrepancy_detector,
    )

    assert result["status"] == "success"


def test_discrepancy_detection_invalid_report():

    result = detect_candidate_discrepancies_tool(
        consistency_report=None,
        submitted_document_types=["resume"],
        detector=fake_discrepancy_detector,
    )

    assert result["status"] == "error"


# ============================================================
# RAG RETRIEVAL
# ============================================================

class FakeRetriever:

    def retrieve(
        self,
        query,
        top_k=5,
        filters=None,
        min_similarity=None,
    ):
        return {
            "query": query,
            "results": [
                {
                    "text": "Example policy",
                    "similarity": 0.9,
                }
            ],
        }


def test_rag_tool_success():

    result = retrieve_policy_information_tool(
        query="degree requirements",
        retriever=FakeRetriever(),
    )

    assert result["status"] == "success"

    assert result["data"]["query"] == (
        "degree requirements"
    )


def test_rag_tool_invalid_query():

    result = retrieve_policy_information_tool(
        query="",
        retriever=FakeRetriever(),
    )

    assert result["status"] == "error"


# ============================================================
# TOOL REGISTRY
# ============================================================

def test_tool_registry():

    tools = list_tools()

    assert "extract_candidate_document" in tools

    assert "retrieve_policy_information" in tools

    assert get_tool(
        "extract_candidate_document"
    ) is extract_candidate_document


def test_unknown_tool():

    try:
        get_tool("unknown")
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError."
        )