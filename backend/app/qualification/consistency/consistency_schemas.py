
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from ..qualification_schemas import SourceOrigin

from pydantic import BaseModel, ConfigDict, Field, model_validator
class ConsistencyStatus(str, Enum):
    CONSISTENT = "consistent"
    INCONSISTENT = "inconsistent"
    NOT_ASSESSED = "not_assessed"
    NEEDS_REVIEW = "needs_review"


class ComparedValue(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    document_type: str
    value: str
    source: Optional[SourceOrigin] = None


class FieldConsistencyResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    field_name: str
    status: ConsistencyStatus
    compared_values: list[ComparedValue] = Field(
        default_factory=list
    )
    explanation: str
    warnings: list[str] = Field(default_factory=list)

class ConsistencyReportSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_fields: int = Field(ge=0)
    consistent_count: int = Field(ge=0)
    inconsistent_count: int = Field(ge=0)
    not_assessed_count: int = Field(ge=0)
    needs_review_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_total(self):
        calculated_total = (
            self.consistent_count
            + self.inconsistent_count
            + self.not_assessed_count
            + self.needs_review_count
        )

        if self.total_fields != calculated_total:
            raise ValueError(
                "total_fields must equal the sum of all status counts"
            )

        return self


class CandidateConsistencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: Optional[str] = None
    candidate_name: Optional[str] = None

    field_results: dict[str, FieldConsistencyResult]

    summary: ConsistencyReportSummary

    overall_status: ConsistencyStatus

    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_report(self):
        if self.summary.total_fields != len(self.field_results):
            raise ValueError(
                "summary.total_fields must match the number of field results"
            )

        actual_counts = {
            status: sum(
                1
                for result in self.field_results.values()
                if result.status == status
            )
            for status in ConsistencyStatus
        }

        expected_counts = {
            ConsistencyStatus.CONSISTENT: self.summary.consistent_count,
            ConsistencyStatus.INCONSISTENT: self.summary.inconsistent_count,
            ConsistencyStatus.NOT_ASSESSED: self.summary.not_assessed_count,
            ConsistencyStatus.NEEDS_REVIEW: self.summary.needs_review_count,
        }

        if actual_counts != expected_counts:
            raise ValueError(
                "Summary counts must match the field-level results"
            )

        if ConsistencyStatus.INCONSISTENT in [
            result.status for result in self.field_results.values()
        ]:
            expected_overall = ConsistencyStatus.INCONSISTENT

        elif ConsistencyStatus.NEEDS_REVIEW in [
            result.status for result in self.field_results.values()
        ]:
            expected_overall = ConsistencyStatus.NEEDS_REVIEW

        elif (
            self.field_results
            and all(
                result.status == ConsistencyStatus.NOT_ASSESSED
                for result in self.field_results.values()
            )
        ):
            expected_overall = ConsistencyStatus.NOT_ASSESSED

        elif any(
            result.status == ConsistencyStatus.NOT_ASSESSED
            for result in self.field_results.values()
        ):
            expected_overall = ConsistencyStatus.NOT_ASSESSED

        else:
            expected_overall = ConsistencyStatus.CONSISTENT

        if self.overall_status != expected_overall:
            raise ValueError(
                "overall_status does not match the field-level results"
            )

        return self