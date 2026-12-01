
import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from backend.app.extraction.evidence_schemas import (
    DocumentEvidenceReport,
    EvidenceReference,
    EvidenceStatus,
    EvidenceReason,
    EvidenceSummary,
    FieldEvidence,
)

from backend.app.validation.evidence_matcher import EvidenceMatcher
from backend.app.validation.source_tracker import SourceTracker


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EXTRACTION_DIR = PROJECT_ROOT / "data" / "processed" / "extraction"
INGESTION_DIR = PROJECT_ROOT / "data" / "processed" / "ingestion"
EVIDENCE_DIR = PROJECT_ROOT / "data" / "processed" / "evidence"


class EvidenceGenerator:
    """
    Generates page-level evidence reports for structured document fields.

    Features:
    1. Flattens nested extraction data into individual field paths.
    2. Matches skills only within the Technical Skills section.
    3. Matches project titles within the Academic Projects section.
    4. Matches semester numbers using exact semester labels.
    5. Detects conflicting labelled source values.
    6. Uses generic deterministic matching as a fallback.
    7. Preserves source file, page number, source text and offsets.
    8. Automatically assigns evidence reason codes.

    Original structured extraction JSON files are never modified.
    """

    VALID_DOCUMENT_TYPES = {
        "resume",
        "transcript",
        "certificate",
    }

    # Labels used to identify source values for important fields.
    LABELS_BY_FIELD = {
        "candidate_name": [
            "Candidate Name",
            "Name",
        ],
        "institution": [
            "Institution",
            "University",
        ],
        "degree": [
            "Degree",
            "Qualification",
        ],
        "graduation_year": [
            "Graduation Year",
            "Year of Graduation",
        ],
        "cgpa": [
            "Final CGPA",
            "CGPA",
        ],
    }

    def __init__(self):
        self.matcher = EvidenceMatcher()

    # ---------------------------------------------------------
    # 1. FLATTEN NESTED EXTRACTION DATA
    # ---------------------------------------------------------

    @staticmethod
    def flatten_fields(
        data: Any,
        prefix: str = "",
    ) -> list[tuple[str, Any]]:
        """
        Convert nested dictionaries and lists into field paths.

        Example:
            education[0].degree
            skills[0]
            semester_results[0].sgpa
        """

        flattened = []

        if isinstance(data, dict):

            for key, value in data.items():

                field_path = (
                    f"{prefix}.{key}"
                    if prefix
                    else key
                )

                flattened.extend(
                    EvidenceGenerator.flatten_fields(
                        value,
                        field_path,
                    )
                )

        elif isinstance(data, list):

            if not data:
                flattened.append((prefix, []))

            else:

                for index, item in enumerate(data):

                    field_path = f"{prefix}[{index}]"

                    flattened.extend(
                        EvidenceGenerator.flatten_fields(
                            item,
                            field_path,
                        )
                    )

        else:

            flattened.append((prefix, data))

        return flattened

    # ---------------------------------------------------------
    # 2. SECTION-BASED EVIDENCE MATCHING
    # ---------------------------------------------------------

    @staticmethod
    def find_section_references(
        value: Any,
        source,
        section_heading: str,
        next_headings: list[str],
    ) -> list[EvidenceReference]:
        """
        Find a value only inside a specified document section.
        """

        if value is None:
            return []

        search_value = str(value).strip().casefold()

        if not search_value:
            return []

        references = []

        expected_heading = section_heading.casefold()

        following_headings = {
            heading.casefold()
            for heading in next_headings
        }

        for page in source.pages:

            text = page.text
            lines = text.splitlines(keepends=True)

            offset = 0
            line_positions = []

            for line in lines:

                clean_line = line.strip()

                line_positions.append(
                    (
                        offset,
                        offset + len(line),
                        clean_line,
                    )
                )

                offset += len(line)

            section_start = None
            section_end = len(text)

            # Locate the requested heading.
            for start, end, line in line_positions:

                if line.casefold() == expected_heading:

                    section_start = end
                    break

            if section_start is None:
                continue

            # Locate the next section heading.
            for start, end, line in line_positions:

                if start < section_start:
                    continue

                if line.casefold() in following_headings:

                    section_end = start
                    break

            # Search only within the selected section.
            for start, end, line in line_positions:

                if start < section_start:
                    continue

                if start >= section_end:
                    continue

                if line.casefold() != search_value:
                    continue

                source_text = text[start:end].rstrip("\r\n")

                if not source_text:
                    continue

                references.append(
                    EvidenceReference(
                        source_file=source.file_name,
                        document_type=source.document_type,
                        page_number=page.page_number,
                        source_text=source_text,
                        start_char=start,
                        end_char=start + len(source_text),
                    )
                )

        return references

    # ---------------------------------------------------------
    # 3. EXACT SEMESTER MATCHING
    # ---------------------------------------------------------

    @staticmethod
    def find_semester_reference(
        semester_number: Any,
        source,
    ) -> list[EvidenceReference]:
        """
        Match exact semester labels.

        Valid:
            Semester 6: 9.54

        Invalid:
            Final CGPA: 6.96/10
        """

        if semester_number is None:
            return []

        try:
            expected_number = int(semester_number)

        except (ValueError, TypeError):
            return []

        references = []

        pattern = re.compile(
            r"^\s*Semester\s+(\d+)\s*:",
            re.IGNORECASE,
        )

        for page in source.pages:

            offset = 0

            for line in page.text.splitlines(keepends=True):

                clean_line = line.rstrip("\r\n")

                match = pattern.match(clean_line)

                if (
                    match
                    and int(match.group(1)) == expected_number
                ):

                    references.append(
                        EvidenceReference(
                            source_file=source.file_name,
                            document_type=source.document_type,
                            page_number=page.page_number,
                            source_text=clean_line,
                            start_char=offset,
                            end_char=offset + len(clean_line),
                        )
                    )

                offset += len(line)

        return references

    # ---------------------------------------------------------
    # 4. NORMALIZE LABELLED VALUES
    # ---------------------------------------------------------

    @staticmethod
    def normalize_label_value(
        value: Any,
        field_name: str,
    ) -> str:
        """
        Normalize values before comparing source occurrences.

        Numeric examples:
            6.96
            6.96/10
            6.960

        Text values are compared case-insensitively.
        """

        raw_value = str(value).strip()

        if field_name in {"cgpa", "graduation_year"}:

            match = re.search(
                r"-?\d+(?:\.\d+)?",
                raw_value,
            )

            if match:

                try:
                    return str(
                        Decimal(match.group()).normalize()
                    )

                except InvalidOperation:
                    pass

        return " ".join(raw_value.casefold().split())

    # ---------------------------------------------------------
    # 5. LABELLED-FIELD CONFLICT DETECTION
    # ---------------------------------------------------------

    def find_labelled_field_evidence(
        self,
        field_name: str,
        value: Any,
        source,
    ) -> FieldEvidence | None:
        """
        Find labelled occurrences of a field.

        FOUND:
            All labelled occurrences contain the same value,
            and that value matches the extracted value.

        AMBIGUOUS:
            Multiple different labelled source values exist.

        NOT_FOUND:
            A labelled source value exists but differs from
            the extracted value.

        None:
            No relevant label exists; use generic matching.
        """

        field_key = field_name.rsplit(".", 1)[-1]

        labels = self.LABELS_BY_FIELD.get(field_key)

        if not labels:
            return None

        sorted_labels = sorted(
            labels,
            key=len,
            reverse=True,
        )

        label_pattern = "|".join(
            re.escape(label)
            for label in sorted_labels
        )

        pattern = re.compile(
            rf"^\s*(?:{label_pattern})\s*:\s*(.*?)\s*$",
            re.IGNORECASE,
        )

        matches = []

        for page in source.pages:

            offset = 0

            for line in page.text.splitlines(keepends=True):

                clean_line = line.rstrip("\r\n")

                match = pattern.match(clean_line)

                if match:

                    source_value = match.group(1).strip()

                    if source_value:

                        normalized_value = (
                            self.normalize_label_value(
                                source_value,
                                field_key,
                            )
                        )

                        reference = EvidenceReference(
                            source_file=source.file_name,
                            document_type=source.document_type,
                            page_number=page.page_number,
                            source_text=clean_line,
                            start_char=offset,
                            end_char=offset + len(clean_line),
                        )

                        matches.append(
                            (normalized_value, reference)
                        )

                offset += len(line)

        # No labelled occurrence: use generic matching.
        if not matches:
            return None

        unique_values = {
            normalized_value
            for normalized_value, reference in matches
        }

        references = [
            reference
            for normalized_value, reference in matches
        ]

        # Different source values indicate a genuine conflict.
        if len(unique_values) > 1:

            return FieldEvidence(
                field_name=field_name,
                value=value,
                status=EvidenceStatus.AMBIGUOUS,
                reason=EvidenceReason.CONFLICTING_SOURCE_VALUES,
                evidence=references,
            )

        # All source occurrences agree.
        source_value = next(iter(unique_values))

        extracted_value = self.normalize_label_value(
            value,
            field_key,
        )

        if source_value == extracted_value:

            return FieldEvidence(
                field_name=field_name,
                value=value,
                status=EvidenceStatus.FOUND,
                reason=EvidenceReason.VALUE_VERIFIED,
                evidence=references,
            )

        # A labelled value exists, but does not support
        # the extracted value.
        return FieldEvidence(
            field_name=field_name,
            value=value,
            status=EvidenceStatus.NOT_FOUND,
            reason=EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND,
            evidence=[],
        )

    # ---------------------------------------------------------
    # 6. DETERMINE EVIDENCE REASON
    # ---------------------------------------------------------

    @staticmethod
    def determine_reason(
        value: Any,
        status: EvidenceStatus,
    ) -> EvidenceReason:
        """
        Determine why a field received its evidence status.
        """

        if value is None or value == []:
            return EvidenceReason.VALUE_NOT_PROVIDED

        if status == EvidenceStatus.FOUND:
            return EvidenceReason.VALUE_VERIFIED

        if status == EvidenceStatus.NOT_FOUND:
            return EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND

        if status == EvidenceStatus.PARTIAL:
            return EvidenceReason.PARTIALLY_SUPPORTED

        if status == EvidenceStatus.AMBIGUOUS:
            return EvidenceReason.CONFLICTING_SOURCE_VALUES

        raise ValueError(
            f"Unsupported evidence status: {status}"
        )

    # ---------------------------------------------------------
    # 7. FIELD-AWARE EVIDENCE GENERATION
    # ---------------------------------------------------------

    def create_field_evidence(
        self,
        field_name: str,
        value: Any,
        source,
    ) -> FieldEvidence:
        """
        Match one extracted field against its original source.

        Specialized matching:
        - Skills
        - Project titles
        - Semester numbers

        Labelled-field matching:
        - Candidate name
        - Institution
        - Degree
        - Graduation year
        - CGPA

        Remaining fields use the generic deterministic matcher.
        """

        # Handle null and empty values.
        if value is None or value == []:

            status = EvidenceStatus.NOT_FOUND

            return FieldEvidence(
                field_name=field_name,
                value=value,
                status=status,
                reason=self.determine_reason(value, status),
                evidence=[],
            )

        references = None

        # Skills: Technical Skills section only.
        if re.fullmatch(r"skills\[\d+\]", field_name):

            references = self.find_section_references(
                value=value,
                source=source,
                section_heading="Technical Skills",
                next_headings=[
                    "Academic Projects",
                    "Application Details",
                ],
            )

        # Project titles: Academic Projects section only.
        elif re.fullmatch(
            r"projects\[\d+\]\.title",
            field_name,
        ):

            references = self.find_section_references(
                value=value,
                source=source,
                section_heading="Academic Projects",
                next_headings=[
                    "Application Details",
                ],
            )

        # Semester numbers: exact semester labels.
        elif field_name.endswith(".semester"):

            references = self.find_semester_reference(
                semester_number=value,
                source=source,
            )

        # All remaining fields first use labelled matching.
        else:

            labelled_record = self.find_labelled_field_evidence(
                field_name=field_name,
                value=value,
                source=source,
            )

            if labelled_record is not None:
                return labelled_record

            # Fall back to the original generic matcher.
            record = self.matcher.match_field(
                field_name=field_name,
                value=value,
                source=source,
            )

            record.reason = self.determine_reason(
                value,
                record.status,
            )

            return record

        # Determine status for specialized matching.
        status = (
            EvidenceStatus.FOUND
            if references
            else EvidenceStatus.NOT_FOUND
        )

        return FieldEvidence(
            field_name=field_name,
            value=value,
            status=status,
            reason=self.determine_reason(value, status),
            evidence=references,
        )

    # ---------------------------------------------------------
    # 8. EVIDENCE SUMMARY
    # ---------------------------------------------------------

    @staticmethod
    def build_summary(
        records: list[FieldEvidence],
    ) -> EvidenceSummary:

        counts = {
            status: sum(
                record.status == status
                for record in records
            )
            for status in EvidenceStatus
        }

        return EvidenceSummary(
            total_fields=len(records),
            found=counts[EvidenceStatus.FOUND],
            not_found=counts[EvidenceStatus.NOT_FOUND],
            ambiguous=counts[EvidenceStatus.AMBIGUOUS],
            partial=counts[EvidenceStatus.PARTIAL],
        )

    # ---------------------------------------------------------
    # 9. GENERATE DOCUMENT EVIDENCE REPORT
    # ---------------------------------------------------------

    def generate(
        self,
        candidate_id: str,
        document_type: str,
        overwrite: bool = False,
    ) -> DocumentEvidenceReport:

        if document_type not in self.VALID_DOCUMENT_TYPES:

            raise ValueError(
                f"Unsupported document type: {document_type}"
            )

        extraction_path = (
            EXTRACTION_DIR
            / document_type
            / f"{candidate_id}_{document_type}_structured.json"
        )

        ingestion_path = (
            INGESTION_DIR
            / document_type
            / f"{candidate_id}_{document_type}.json"
        )

        output_path = (
            EVIDENCE_DIR
            / document_type
            / f"{candidate_id}_{document_type}_evidence.json"
        )

        # Validate required input files.
        if not extraction_path.exists():

            raise FileNotFoundError(
                f"Extraction file not found: {extraction_path}"
            )

        if not ingestion_path.exists():

            raise FileNotFoundError(
                f"Ingestion file not found: {ingestion_path}"
            )

        # Prevent accidental overwriting.
        if output_path.exists() and not overwrite:

            raise FileExistsError(
                f"Evidence report already exists: {output_path}. "
                "Use --overwrite to regenerate it."
            )

        # Load structured extraction.
        extraction_data = json.loads(
            extraction_path.read_text(
                encoding="utf-8"
            )
        )

        metadata = extraction_data.get("metadata", {})
        extracted_fields = extraction_data.get("data")

        if not isinstance(extracted_fields, dict):

            raise ValueError(
                "Extraction JSON must contain a dictionary under 'data'."
            )

        if metadata.get("candidate_id") != candidate_id:

            raise ValueError(
                "Candidate ID in extraction metadata does not match."
            )

        if metadata.get("document_type") != document_type:

            raise ValueError(
                "Document type in extraction metadata does not match."
            )

        # Load original page-level source.
        source = SourceTracker.load_source(
            ingestion_path
        )

        if source.candidate_id != candidate_id:

            raise ValueError(
                "Candidate ID in ingestion source does not match."
            )

        if source.document_type != document_type:

            raise ValueError(
                "Document type in ingestion source does not match."
            )

        # Flatten nested extracted fields.
        flattened_fields = self.flatten_fields(
            extracted_fields
        )

        records = []

        for field_name, value in flattened_fields:

            record = self.create_field_evidence(
                field_name=field_name,
                value=value,
                source=source,
            )

            records.append(record)

        # Calculate evidence statistics.
        summary = self.build_summary(records)

        # Build validated report.
        report = DocumentEvidenceReport(
            candidate_id=candidate_id,
            document_type=document_type,
            source_file=source.file_name,
            page_count=source.page_count,
            records=records,
            summary=summary,
        )

        # Save report separately from extraction outputs.
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )

        return report


# -------------------------------------------------------------
# 10. COMMAND-LINE INTERFACE
# -------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Generate page-level evidence reports."
    )

    parser.add_argument(
        "--candidate-id",
        required=True,
        help="Candidate ID, e.g. CAND0001",
    )

    parser.add_argument(
        "--document-type",
        required=True,
        choices=[
            "resume",
            "transcript",
            "certificate",
        ],
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing evidence report.",
    )

    args = parser.parse_args()

    generator = EvidenceGenerator()

    report = generator.generate(
        candidate_id=args.candidate_id,
        document_type=args.document_type,
        overwrite=args.overwrite,
    )

    output_path = (
        EVIDENCE_DIR
        / args.document_type
        / f"{args.candidate_id}_{args.document_type}_evidence.json"
    )

    print("\nEvidence report generated successfully.")
    print("-" * 50)

    print(f"Candidate: {report.candidate_id}")
    print(f"Document: {report.document_type}")
    print(f"Source: {report.source_file}")
    print(f"Total fields: {report.summary.total_fields}")
    print(f"Found: {report.summary.found}")
    print(f"Not found: {report.summary.not_found}")
    print(f"Ambiguous: {report.summary.ambiguous}")
    print(f"Partial: {report.summary.partial}")

    print("\nOutput:")
    print(output_path)


if __name__ == "__main__":
    main()
