
"""Build and validate consolidated candidate qualification profiles."""

from typing import Optional

from pydantic import ValidationError

from .qualification_normalizer import normalize_candidate_qualifications
from .qualification_schemas import CandidateQualificationProfile


DOCUMENT_TYPES = {"resume", "transcript", "certificate"}


def build_candidate_profile(
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
    expected_candidate_id: Optional[str] = None,
) -> CandidateQualificationProfile:
    """Build a profile from whichever structured documents are available."""

    supplied_documents = {
        "resume": resume_document,
        "transcript": transcript_document,
        "certificate": certificate_document,
    }

    profile = normalize_candidate_qualifications(
        resume_document=resume_document,
        transcript_document=transcript_document,
        certificate_document=certificate_document,
    )

    # Report missing inputs instead of silently treating them as complete.
    for document_type, document in supplied_documents.items():
        if document is None:
            profile.warnings.append(
                f"Missing source document: {document_type}."
            )

    # Check every supplied document's metadata against the expected ID.
    if expected_candidate_id:
        for document_type, document in supplied_documents.items():
            if document is None:
                continue

            metadata = document.get("metadata", {})
            metadata = metadata if isinstance(metadata, dict) else {}
            document_candidate_id = metadata.get("candidate_id")

            if document_candidate_id and document_candidate_id != expected_candidate_id:
                profile.warnings.append(
                    f"Candidate ID mismatch in {document_type}: "
                    f"expected {expected_candidate_id}, "
                    f"found {document_candidate_id}."
                )

        if not profile.candidate_id:
            profile.candidate_id = expected_candidate_id
            profile.warnings.append(
                "Candidate ID was taken from the input filename because "
                "the structured documents did not provide one."
            )

    return profile


def validate_candidate_profile(
    profile: CandidateQualificationProfile,
    expected_candidate_id: Optional[str] = None,
) -> list[str]:
    """Return validation errors. An empty list means structural checks passed."""

    errors: list[str] = []

    # Revalidate through Pydantic, even if the input is already a model.
    try:
        CandidateQualificationProfile.model_validate(
            profile.model_dump(mode="python")
        )
    except ValidationError as exc:
        errors.append(f"Pydantic validation failed: {exc}")

    if expected_candidate_id and profile.candidate_id != expected_candidate_id:
        errors.append(
            f"Profile candidate_id mismatch: expected "
            f"{expected_candidate_id}, found {profile.candidate_id}."
        )

    invalid_document_types = (
        set(profile.source_document_types) - DOCUMENT_TYPES
    )
    if invalid_document_types:
        errors.append(
            "Unsupported source document types: "
            + ", ".join(sorted(invalid_document_types))
        )

    # Each education record must retain at least one source reference.
    for index, education in enumerate(profile.education):
        if not education.sources:
            errors.append(
                f"Education record {index} has no source references."
            )

    # Each skill, score, experience record and certification must retain
    # its source reference.
    source_backed_groups = {
        "skill": profile.skills,
        "academic score": profile.academic_scores,
        "experience": profile.experience,
        "certification": profile.certifications,
    }

    for group_name, records in source_backed_groups.items():
        for index, record in enumerate(records):
            if not record.source.document_type or not record.source.field_path:
                errors.append(
                    f"{group_name.title()} record {index} has incomplete "
                    "source information."
                )

    return errors
