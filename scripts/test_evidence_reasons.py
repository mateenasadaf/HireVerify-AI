
from backend.app.extraction.evidence_schemas import (
    EvidenceReference,
    EvidenceStatus,
    EvidenceReason,
    FieldEvidence,
)


def make_reference(text, start):
    return EvidenceReference(
        source_file="CAND0001_transcript.pdf",
        document_type="transcript",
        page_number=1,
        source_text=text,
        start_char=start,
        end_char=start + len(text),
    )


# Test 1: Verified evidence
found = FieldEvidence(
    field_name="cgpa",
    value=6.96,
    status=EvidenceStatus.FOUND,
    reason=EvidenceReason.VALUE_VERIFIED,
    evidence=[
        make_reference("Final CGPA: 6.96/10", 100)
    ],
)

assert found.status == EvidenceStatus.FOUND
assert found.reason == EvidenceReason.VALUE_VERIFIED


# Test 2: Value not provided
missing = FieldEvidence(
    field_name="phone",
    value=None,
    status=EvidenceStatus.NOT_FOUND,
    reason=EvidenceReason.VALUE_NOT_PROVIDED,
    evidence=[],
)

assert missing.reason == EvidenceReason.VALUE_NOT_PROVIDED


# Test 3: Value not found in source
unsupported = FieldEvidence(
    field_name="professional_summary",
    value="Experienced cloud architect",
    status=EvidenceStatus.NOT_FOUND,
    reason=EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND,
    evidence=[],
)

assert unsupported.reason == EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND


# Test 4: Partially supported collection
partial = FieldEvidence(
    field_name="skills",
    value=["Python", "SQL", "Quantum Computing"],
    status=EvidenceStatus.PARTIAL,
    reason=EvidenceReason.PARTIALLY_SUPPORTED,
    evidence=[
        make_reference("Python", 10),
        make_reference("SQL", 20),
    ],
)

assert partial.status == EvidenceStatus.PARTIAL


# Test 5: Conflicting source values
ambiguous = FieldEvidence(
    field_name="graduation_year",
    value=2023,
    status=EvidenceStatus.AMBIGUOUS,
    reason=EvidenceReason.CONFLICTING_SOURCE_VALUES,
    evidence=[
        make_reference("Graduation Year: 2023", 30),
        make_reference("Graduation Year: 2024", 60),
    ],
)

assert ambiguous.status == EvidenceStatus.AMBIGUOUS

print("All 5 evidence reason tests passed.")
