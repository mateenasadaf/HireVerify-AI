
import pytest

from pydantic import ValidationError

from backend.app.extraction.evidence_schemas import (
    DocumentEvidenceReport,
    EvidenceReason,
    EvidenceReference,
    EvidenceStatus,
    EvidenceSummary,
    FieldEvidence,
)


def make_reference(
    source_text="Name: Ada Lovelace",
    page_number=1,
    start_char=0,
):
    return EvidenceReference(
        source_file="candidate_resume.pdf",
        document_type="resume",
        page_number=page_number,
        source_text=source_text,
        start_char=start_char,
        end_char=start_char + len(source_text),
    )


def make_field(
    status=EvidenceStatus.FOUND,
    evidence=None,
    reason=EvidenceReason.VALUE_VERIFIED,
):
    return FieldEvidence(
        field_name="candidate_name",
        value="Ada Lovelace",
        status=status,
        reason=reason,
        evidence=evidence or [],
    )


# ---------------------------------------------------------
# EvidenceReference tests
# ---------------------------------------------------------

def test_valid_evidence_reference():
    reference = make_reference()

    assert reference.page_number == 1
    assert reference.source_text == "Name: Ada Lovelace"
    assert reference.end_char - reference.start_char == len(
        reference.source_text
    )


def test_reference_allows_both_offsets_to_be_missing():
    reference = EvidenceReference(
        source_file="resume.pdf",
        document_type="resume",
        page_number=1,
        source_text="Ada Lovelace",
    )

    assert reference.start_char is None
    assert reference.end_char is None


def test_reference_rejects_only_one_offset():
    with pytest.raises(ValidationError):
        EvidenceReference(
            source_file="resume.pdf",
            document_type="resume",
            page_number=1,
            source_text="Ada Lovelace",
            start_char=0,
        )


def test_reference_rejects_invalid_offset_order():
    with pytest.raises(ValidationError):
        EvidenceReference(
            source_file="resume.pdf",
            document_type="resume",
            page_number=1,
            source_text="Ada",
            start_char=5,
            end_char=3,
        )


def test_reference_rejects_offset_length_mismatch():
    with pytest.raises(ValidationError):
        EvidenceReference(
            source_file="resume.pdf",
            document_type="resume",
            page_number=1,
            source_text="Ada",
            start_char=0,
            end_char=10,
        )


def test_reference_rejects_page_number_zero():
    with pytest.raises(ValidationError):
        make_reference(page_number=0)


def test_reference_rejects_empty_source_text():
    with pytest.raises(ValidationError):
        make_reference(source_text="")


def test_reference_rejects_invalid_document_type():
    with pytest.raises(ValidationError):
        EvidenceReference(
            source_file="resume.pdf",
            document_type="unknown",
            page_number=1,
            source_text="Ada",
        )


def test_reference_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        EvidenceReference(
            source_file="resume.pdf",
            document_type="resume",
            page_number=1,
            source_text="Ada",
            unexpected_field="not allowed",
        )


# ---------------------------------------------------------
# FieldEvidence tests
# ---------------------------------------------------------

def test_found_requires_at_least_one_reference():
    reference = make_reference()

    record = make_field(
        status=EvidenceStatus.FOUND,
        evidence=[reference],
    )

    assert record.status == EvidenceStatus.FOUND


def test_found_rejects_empty_evidence():
    with pytest.raises(ValidationError):
        make_field(
            status=EvidenceStatus.FOUND,
            evidence=[],
        )


def test_not_found_requires_zero_references():
    record = make_field(
        status=EvidenceStatus.NOT_FOUND,
        evidence=[],
        reason=EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND,
    )

    assert record.status == EvidenceStatus.NOT_FOUND


def test_not_found_rejects_references():
    with pytest.raises(ValidationError):
        make_field(
            status=EvidenceStatus.NOT_FOUND,
            evidence=[make_reference()],
            reason=EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND,
        )


def test_ambiguous_requires_two_references():
    record = make_field(
        status=EvidenceStatus.AMBIGUOUS,
        evidence=[
            make_reference("Graduation Year: 2023"),
            make_reference(
                "Graduation Year: 2024",
                start_char=22,
            ),
        ],
        reason=EvidenceReason.CONFLICTING_SOURCE_VALUES,
    )

    assert len(record.evidence) == 2


def test_ambiguous_rejects_one_reference():
    with pytest.raises(ValidationError):
        make_field(
            status=EvidenceStatus.AMBIGUOUS,
            evidence=[make_reference()],
            reason=EvidenceReason.CONFLICTING_SOURCE_VALUES,
        )


def test_ambiguous_rejects_wrong_reason():
    with pytest.raises(ValidationError):
        make_field(
            status=EvidenceStatus.AMBIGUOUS,
            evidence=[
                make_reference("Year: 2023"),
                make_reference("Year: 2024", start_char=11),
            ],
            reason=EvidenceReason.VALUE_VERIFIED,
        )


def test_partial_requires_at_least_one_reference():
    record = make_field(
        status=EvidenceStatus.PARTIAL,
        evidence=[make_reference()],
        reason=EvidenceReason.PARTIALLY_SUPPORTED,
    )

    assert record.status == EvidenceStatus.PARTIAL


def test_partial_rejects_empty_evidence():
    with pytest.raises(ValidationError):
        make_field(
            status=EvidenceStatus.PARTIAL,
            evidence=[],
            reason=EvidenceReason.PARTIALLY_SUPPORTED,
        )


def test_partial_rejects_wrong_reason():
    with pytest.raises(ValidationError):
        make_field(
            status=EvidenceStatus.PARTIAL,
            evidence=[make_reference()],
            reason=EvidenceReason.VALUE_VERIFIED,
        )


# ---------------------------------------------------------
# EvidenceSummary tests
# ---------------------------------------------------------

def test_valid_evidence_summary():
    summary = EvidenceSummary(
        total_fields=4,
        found=2,
        not_found=1,
        ambiguous=1,
        partial=0,
    )

    assert summary.total_fields == 4


def test_summary_rejects_incorrect_total():
    with pytest.raises(ValidationError):
        EvidenceSummary(
            total_fields=5,
            found=2,
            not_found=1,
            ambiguous=1,
            partial=0,
        )


def test_summary_rejects_negative_counts():
    with pytest.raises(ValidationError):
        EvidenceSummary(
            total_fields=1,
            found=-1,
            not_found=2,
            ambiguous=0,
            partial=0,
        )


# ---------------------------------------------------------
# DocumentEvidenceReport tests
# ---------------------------------------------------------

def test_valid_document_evidence_report():
    record = make_field(
        evidence=[make_reference()]
    )

    report = DocumentEvidenceReport(
        candidate_id="CANDTEST001",
        document_type="resume",
        source_file="candidate_resume.pdf",
        page_count=1,
        records=[record],
        summary=EvidenceSummary(
            total_fields=1,
            found=1,
            not_found=0,
            ambiguous=0,
            partial=0,
        ),
    )

    assert report.candidate_id == "CANDTEST001"
    assert len(report.records) == 1
    assert report.generated_at is not None


def test_report_rejects_record_count_mismatch():
    with pytest.raises(ValidationError):
        DocumentEvidenceReport(
            candidate_id="CANDTEST001",
            document_type="resume",
            source_file="candidate_resume.pdf",
            page_count=1,
            records=[],
            summary=EvidenceSummary(
                total_fields=1,
                found=1,
                not_found=0,
                ambiguous=0,
                partial=0,
            ),
        )


def test_report_rejects_status_count_mismatch():
    record = make_field(
        evidence=[make_reference()]
    )

    with pytest.raises(ValidationError):
        DocumentEvidenceReport(
            candidate_id="CANDTEST001",
            document_type="resume",
            source_file="candidate_resume.pdf",
            page_count=1,
            records=[record],
            summary=EvidenceSummary(
                total_fields=1,
                found=0,
                not_found=1,
                ambiguous=0,
                partial=0,
            ),
        )


def test_report_rejects_invalid_document_type():
    with pytest.raises(ValidationError):
        DocumentEvidenceReport(
            candidate_id="CANDTEST001",
            document_type="unknown",
            source_file="candidate.pdf",
            page_count=1,
            records=[],
            summary=EvidenceSummary(
                total_fields=0,
                found=0,
                not_found=0,
                ambiguous=0,
                partial=0,
            ),
        )
