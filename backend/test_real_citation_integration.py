
"""
HireVerify AI - Real OpenRouter Citation Integration Test

Tests:
1. Real response generation through OpenRouter.
2. Citation attachment to generated responses.
3. Semantic citation validation through a separate LLM.
4. Detection of missing, invalid, unsupported, and contradicted claims.

Run:
    python -u backend/test_real_citation_integration.py
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from backend.app.rag.grounded_response_generator import (
    GroundedResponseGenerator
)


# ============================================================
# 2. TEST DATA
# ============================================================

POLICY_TEXT = (
    "Employees must submit their leave applications at least "
    "three working days before the requested leave date. "
    "Emergency leave may be considered by the HR department "
    "on a case-by-case basis."
)

CONTEXT_RESULT = {
    "status": "success",

    "context": (
        "[S1]\n"
        + POLICY_TEXT
    ),

    "sources": [
        {
            "citation_id": "S1",
            "chunk_id": "integration_test_chunk_001",
            "source_reference": "leave_policy_test_document.pdf",
            "similarity_score": 0.95,
            "text": POLICY_TEXT
        }
    ],

    "retrieval_results": [
        {
            "chunk_id": "integration_test_chunk_001",
            "text": POLICY_TEXT,
            "similarity_score": 0.95,
            "metadata": {
                "source": "leave_policy_test_document.pdf"
            }
        }
    ]
}

QUERY = (
    "How many working days in advance must employees submit "
    "their leave applications?"
)


# ============================================================
# 3. DISPLAY HELPERS
# ============================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def print_json(data):
    print(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str
        )
    )


# ============================================================
# 4. VALIDATION CHECKS
# ============================================================

def validate_generation(result):
    """
    Validate the response-generation result.
    """

    answer = result.get("answer", "")

    assert result.get("status") == "success", (
        f"Response generation failed: {result.get('status')}"
    )

    assert isinstance(answer, str) and answer.strip(), (
        "Generated answer is empty."
    )

    assert "[S1]" in answer, (
        "Generated answer does not contain citation [S1]."
    )

    citations = result.get("citations", [])

    assert citations, (
        "No citations were attached to the generated response."
    )

    citation_ids = {
        citation.get("citation_id")
        for citation in citations
    }

    assert "S1" in citation_ids, (
        "Source S1 is missing from the attached citation metadata."
    )

    print("\nGeneration checks: PASSED")


def validate_semantic_result(validation):
    """
    Validate the semantic citation-validation result.

    A successful test requires every detected factual claim
    to have a valid, supported citation.
    """

    assert isinstance(validation, dict), (
        "Citation validation result is not a dictionary."
    )

    assert validation.get("status") == "completed", (
        "Semantic citation validation did not complete."
    )

    assert validation.get("is_accurate") is True, (
        "The validator did not mark the response as accurate."
    )

    verdict_counts = validation.get("verdict_counts", {})

    assert isinstance(verdict_counts, dict), (
        "verdict_counts is missing or invalid."
    )

    problematic_verdicts = [
        "missing_citation",
        "invalid_citation",
        "unsupported",
        "contradicted",
        "uncertain"
    ]

    problems = {
        verdict: verdict_counts.get(verdict, 0)
        for verdict in problematic_verdicts
        if verdict_counts.get(verdict, 0) > 0
    }

    assert not problems, (
        "Citation validation identified problems: "
        + json.dumps(problems)
    )

    total_claims = validation.get("total_claims", 0)

    supported_claims = validation.get("supported_claims", 0)

    assert total_claims > 0, (
        "The validator did not identify any claims."
    )

    assert supported_claims == total_claims, (
        f"Only {supported_claims}/{total_claims} claims "
        "were marked as supported."
    )

    uncited_claim_ids = validation.get("uncited_claim_ids", [])

    assert not uncited_claim_ids, (
        f"Claims without citations: {uncited_claim_ids}"
    )

    invalid_citations = validation.get("invalid_citations", [])

    assert not invalid_citations, (
        f"Invalid citations found: {invalid_citations}"
    )

    print("\nSemantic validation checks: PASSED")


# ============================================================
# 5. DISPLAY CLAIM-LEVEL RESULTS
# ============================================================

def display_claim_results(validation):
    """
    Display the semantic verdict for every extracted claim.
    """

    print_section("CLAIM-LEVEL VALIDATION RESULTS")

    claims = validation.get("claims", [])

    if not claims:
        print("No individual claim results were returned.")
        return

    for index, claim in enumerate(claims, start=1):

        print(f"\nClaim {index}")
        print("-" * 50)

        print("Claim ID:", claim.get("claim_id"))
        print("Statement:", claim.get("claim"))
        print("Citations:", claim.get("citations", []))
        print("Verdict:", claim.get("verdict"))
        print("Reason:", claim.get("reason"))


# ============================================================
# 6. MAIN INTEGRATION TEST
# ============================================================

def main():

    print_section(
        "HIREVERIFY AI - REAL OPENROUTER CITATION INTEGRATION TEST"
    )

    # --------------------------------------------------------
    # STEP 1: Initialize generator
    # --------------------------------------------------------

    print("\n[1] Initializing GroundedResponseGenerator...")

    generator = GroundedResponseGenerator()

    print("Response model:", generator.model_name)

    print(
        "Citation validator:",
        "Enabled"
        if generator.citation_accuracy_validator
        else "Disabled"
    )

    if generator.citation_accuracy_validator is None:
        raise RuntimeError(
            "Citation validator was not initialized. "
            "Check OPENROUTER_API_KEY and generator configuration."
        )

    # --------------------------------------------------------
    # STEP 2: Display question and source
    # --------------------------------------------------------

    print_section("TEST INPUT")

    print("\nUser question:")
    print(QUERY)

    print("\nPolicy source:")
    print(POLICY_TEXT)

    # --------------------------------------------------------
    # STEP 3: Generate response
    # --------------------------------------------------------

    print_section("RESPONSE GENERATION")

    print(
        "Calling the response-generation LLM through OpenRouter..."
    )

    result = generator.generate(
        query=QUERY,
        context_result=CONTEXT_RESULT
    )

    # --------------------------------------------------------
    # STEP 4: Display generated response
    # --------------------------------------------------------

    print_section("GENERATION RESULT")

    print("Status:", result.get("status"))

    print("\nGenerated answer:")
    print(result.get("answer"))

    print("\nCitation count:")
    print(result.get("citation_count"))

    print("\nAttached citations:")

    print_json(result.get("citations", []))

    # --------------------------------------------------------
    # STEP 5: Verify response generation
    # --------------------------------------------------------

    print_section("RESPONSE GENERATION CHECKS")

    validate_generation(result)

    # --------------------------------------------------------
    # STEP 6: Retrieve semantic validation result
    # --------------------------------------------------------

    print_section("SEMANTIC CITATION VALIDATION")

    validation = result.get("citation_validation")

    if validation is None:
        raise AssertionError(
            "citation_validation is missing from the final result."
        )

    print_json(validation)

    # --------------------------------------------------------
    # STEP 7: Display individual claims
    # --------------------------------------------------------

    display_claim_results(validation)

    # --------------------------------------------------------
    # STEP 8: Verify semantic validation
    # --------------------------------------------------------

    print_section("SEMANTIC VALIDATION CHECKS")

    validate_semantic_result(validation)

    # --------------------------------------------------------
    # STEP 9: Final summary
    # --------------------------------------------------------

    print_section("FINAL INTEGRATION TEST SUMMARY")

    print("Response generation: PASSED")
    print("Citation attachment: PASSED")
    print("Semantic validation: PASSED")

    print(
        "Total claims:",
        validation.get("total_claims")
    )

    print(
        "Supported claims:",
        validation.get("supported_claims")
    )

    print(
        "Accuracy:",
        validation.get("accuracy")
    )

    print("\nOVERALL RESULT: PASSED")

    print(
        "\nBoth OpenRouter stages completed and "
        "the citation validation checks passed."
    )

    print("=" * 65)


# ============================================================
# 7. EXECUTION
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except AssertionError as error:

        print_section("INTEGRATION TEST FAILED")

        print("Reason:", error)

        sys.exit(1)

    except Exception as error:

        print_section("INTEGRATION TEST ERROR")

        print("Error type:", type(error).__name__)
        print("Error:", error)

        raise
