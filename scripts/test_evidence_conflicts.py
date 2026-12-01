
from types import SimpleNamespace

from backend.app.extraction.evidence_generator import EvidenceGenerator
from backend.app.extraction.evidence_schemas import (
    EvidenceStatus,
    EvidenceReason,
)


# Initialize the evidence generator.
generator = EvidenceGenerator()


def make_source(text):
    """
    Create a lightweight source document for testing.

    This avoids loading actual PDF or ingestion files.
    """

    page = SimpleNamespace(
        page_number=1,
        text=text,
    )

    return SimpleNamespace(
        file_name="TEST_transcript.pdf",
        document_type="transcript",
        pages=[page],
    )


# ============================================================
# TEST 1: Identical repeated values must remain FOUND.
# ============================================================

source = make_source(
    "Graduation Year: 2023\n"
    "Graduation Year: 2023\n"
)

result = generator.find_labelled_field_evidence(
    "graduation_year",
    2023,
    source,
)

assert result.status == EvidenceStatus.FOUND
assert result.reason == EvidenceReason.VALUE_VERIFIED
assert len(result.evidence) == 2

print("Test 1 passed: Identical repeated values.")


# ============================================================
# TEST 2: Different graduation years must be AMBIGUOUS.
# ============================================================

source = make_source(
    "Graduation Year: 2023\n"
    "Graduation Year: 2024\n"
)

result = generator.find_labelled_field_evidence(
    "graduation_year",
    2023,
    source,
)

assert result.status == EvidenceStatus.AMBIGUOUS
assert result.reason == EvidenceReason.CONFLICTING_SOURCE_VALUES
assert len(result.evidence) == 2

print("Test 2 passed: Conflicting graduation years.")


# ============================================================
# TEST 3: Different CGPA values must be AMBIGUOUS.
# ============================================================

source = make_source(
    "Final CGPA: 6.96/10\n"
    "CGPA: 7.20/10\n"
)

result = generator.find_labelled_field_evidence(
    "cgpa",
    6.96,
    source,
)

assert result.status == EvidenceStatus.AMBIGUOUS
assert result.reason == EvidenceReason.CONFLICTING_SOURCE_VALUES
assert len(result.evidence) == 2

print("Test 3 passed: Conflicting CGPA values.")


# ============================================================
# TEST 4: A single different source value is NOT_FOUND.
# ============================================================

source = make_source(
    "Graduation Year: 2024\n"
)

result = generator.find_labelled_field_evidence(
    "graduation_year",
    2023,
    source,
)

assert result.status == EvidenceStatus.NOT_FOUND
assert result.reason == EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND
assert len(result.evidence) == 0

print("Test 4 passed: Extracted value differs from source.")


# ============================================================
# TEST 5: Numeric formatting differences are accepted.
# ============================================================

source = make_source(
    "Final CGPA: 6.960/10\n"
)

result = generator.find_labelled_field_evidence(
    "cgpa",
    6.96,
    source,
)

assert result.status == EvidenceStatus.FOUND
assert result.reason == EvidenceReason.VALUE_VERIFIED

print("Test 5 passed: Numeric normalization.")


# ============================================================
# TEST 6: Main evidence generation detects a genuine conflict.
# ============================================================

source = make_source(
    "Graduation Year: 2023\n"
    "Graduation Year: 2024\n"
)

result = generator.create_field_evidence(
    field_name="graduation_year",
    value=2023,
    source=source,
)
print("\nDEBUG TEST 6")
print("Status:", result.status)
print("Reason:", result.reason)
print("Evidence count:", len(result.evidence))
print("Evidence:", result.evidence)

assert result.status == EvidenceStatus.AMBIGUOUS
assert result.reason == EvidenceReason.CONFLICTING_SOURCE_VALUES
assert len(result.evidence) == 2

print("Test 6 passed: Main evidence generation detects conflicts.")


# ============================================================
# TEST 7: Main evidence generation accepts identical values.
# ============================================================

source = make_source(
    "Graduation Year: 2023\n"
    "Graduation Year: 2023\n"
)

result = generator.create_field_evidence(
    field_name="graduation_year",
    value=2023,
    source=source,
)

assert result.status == EvidenceStatus.FOUND
assert result.reason == EvidenceReason.VALUE_VERIFIED
assert len(result.evidence) == 2

print("Test 7 passed: Main evidence generation accepts repeated values.")


# ============================================================
# FINAL RESULT
# ============================================================

print("\nAll 7 conflict detection and integration tests passed.")
