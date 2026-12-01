
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class EvidenceStatus(str, Enum):
    FOUND = "FOUND"
    NOT_FOUND = "NOT_FOUND"
    AMBIGUOUS = "AMBIGUOUS"
    PARTIAL = "PARTIAL"


class EvidenceReason(str, Enum):
    VALUE_VERIFIED = "VALUE_VERIFIED"
    VALUE_NOT_PROVIDED = "VALUE_NOT_PROVIDED"
    SOURCE_EVIDENCE_NOT_FOUND = "SOURCE_EVIDENCE_NOT_FOUND"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    CONFLICTING_SOURCE_VALUES = "CONFLICTING_SOURCE_VALUES"


class EvidenceReference(BaseModel):

    model_config = ConfigDict(extra="forbid")

    source_file: str = Field(min_length=1)

    document_type: Literal[
        "resume",
        "transcript",
        "certificate",
    ]

    page_number: int = Field(ge=1)

    source_text: str = Field(min_length=1)

    start_char: int | None = Field(default=None, ge=0)

    end_char: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_character_offsets(self):

        if self.start_char is None and self.end_char is None:
            return self

        if self.start_char is None or self.end_char is None:
            raise ValueError(
                "Both start_char and end_char must be provided together."
            )

        if self.end_char <= self.start_char:
            raise ValueError(
                "end_char must be greater than start_char."
            )

        if self.end_char - self.start_char != len(self.source_text):
            raise ValueError(
                "Character offset length must match source_text length."
            )

        return self


class FieldEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(min_length=1)

    value: Any

    status: EvidenceStatus

    reason: EvidenceReason | None = None

    evidence: list[EvidenceReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence_status(self):

        evidence_count = len(self.evidence)

        if self.status == EvidenceStatus.FOUND and evidence_count < 1:
            raise ValueError(
                "FOUND requires at least one evidence reference."
            )

        if self.status == EvidenceStatus.NOT_FOUND and evidence_count != 0:
            raise ValueError(
                "NOT_FOUND must not contain evidence references."
            )

        if self.status == EvidenceStatus.AMBIGUOUS and evidence_count < 2:
            raise ValueError(
                "AMBIGUOUS requires at least two evidence references."
            )

        if self.status == EvidenceStatus.PARTIAL and evidence_count < 1:
            raise ValueError(
                "PARTIAL requires at least one evidence reference."
            )

        if (
            self.status == EvidenceStatus.AMBIGUOUS
            and self.reason is not None
            and self.reason != EvidenceReason.CONFLICTING_SOURCE_VALUES
        ):
            raise ValueError(
                "AMBIGUOUS evidence must have a conflicting-values reason."
            )

        if (
            self.status == EvidenceStatus.PARTIAL
            and self.reason is not None
            and self.reason != EvidenceReason.PARTIALLY_SUPPORTED
        ):
            raise ValueError(
                "PARTIAL evidence must have a partially-supported reason."
            )

        return self


class EvidenceSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total_fields: int = Field(ge=0)

    found: int = Field(ge=0)

    not_found: int = Field(ge=0)

    ambiguous: int = Field(ge=0)

    partial: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_total(self):

        status_total = (
            self.found
            + self.not_found
            + self.ambiguous
            + self.partial
        )

        if status_total != self.total_fields:
            raise ValueError(
                "Evidence status counts must add up to total_fields."
            )

        return self


class DocumentEvidenceReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)

    document_type: Literal[
        "resume",
        "transcript",
        "certificate",
    ]

    source_file: str = Field(min_length=1)

    page_count: int = Field(ge=0)

    records: list[FieldEvidence] = Field(default_factory=list)

    summary: EvidenceSummary

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def validate_report_summary(self):

        if self.summary.total_fields != len(self.records):
            raise ValueError(
                "Summary total_fields must equal the number of records."
            )

        actual_counts = {
            status: sum(
                record.status == status
                for record in self.records
            )
            for status in EvidenceStatus
        }

        expected_counts = {
            EvidenceStatus.FOUND: self.summary.found,
            EvidenceStatus.NOT_FOUND: self.summary.not_found,
            EvidenceStatus.AMBIGUOUS: self.summary.ambiguous,
            EvidenceStatus.PARTIAL: self.summary.partial,
        }

        if actual_counts != expected_counts:
            raise ValueError(
                "Evidence summary does not match actual record statuses."
            )

        return self
