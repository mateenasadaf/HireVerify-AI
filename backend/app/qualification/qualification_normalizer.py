
import re
from typing import Any, Optional

from .normalization_rules import (
    CERTIFICATION_ALIASES,
    DEGREE_PATTERNS,
    SKILL_ALIASES,
    SPECIALIZATION_ALIASES,
    clean_lookup_text,
)

from .qualification_schemas import (
    CandidateQualificationProfile,
    NormalizationStatus,
    NormalizedAcademicScore,
    NormalizedCertification,
    NormalizedEducation,
    NormalizedExperience,
    NormalizedSkill,
    SourceOrigin,
)


# =========================================================
# DOCUMENT HELPERS
# =========================================================

def _as_document_parts(
    document: Optional[dict],
) -> tuple[dict, dict]:

    if not isinstance(document, dict):
        return {}, {}

    metadata = document.get("metadata", {})
    data = document.get("data", document)

    return (
        metadata if isinstance(metadata, dict) else {},
        data if isinstance(data, dict) else {},
    )


def _source(
    metadata: dict,
    document_type: str,
    field_path: str,
) -> SourceOrigin:

    return SourceOrigin(
        document_type=document_type,
        field_path=field_path,
        source_file=metadata.get("source_file"),
    )


# =========================================================
# 3.3.2 DEGREE NORMALIZATION
# =========================================================

def normalize_degree(value: Optional[str]) -> dict:

    if value is None or not str(value).strip():

        return {
            "original_degree": value,
            "normalized_degree": None,
            "degree_level": None,
            "degree_status": NormalizationStatus.MISSING,
            "original_specialization": None,
            "normalized_specialization": None,
            "specialization_status": NormalizationStatus.MISSING,
        }

    original = str(value).strip()

    candidate = re.sub(r"\s+", " ", original)

    for pattern, canonical_degree, level in DEGREE_PATTERNS:

        match = re.match(
            pattern,
            candidate,
            flags=re.IGNORECASE,
        )

        if match:

            remainder = candidate[match.end():].strip()

            remainder = re.sub(
                r"^(?:in|of)\s+",
                "",
                remainder,
                flags=re.IGNORECASE,
            )

            remainder = remainder.lstrip(" -,:").strip()

            normalized_spec, spec_status = normalize_specialization(
                remainder or None
            )

            return {
                "original_degree": original,
                "normalized_degree": canonical_degree,
                "degree_level": level,
                "degree_status": NormalizationStatus.NORMALIZED,
                "original_specialization": remainder or None,
                "normalized_specialization": normalized_spec,
                "specialization_status": spec_status,
            }

    # Preserve unfamiliar degree names instead of guessing.
    return {
        "original_degree": original,
        "normalized_degree": original,
        "degree_level": None,
        "degree_status": NormalizationStatus.UNRECOGNIZED,
        "original_specialization": None,
        "normalized_specialization": None,
        "specialization_status": NormalizationStatus.MISSING,
    }


# =========================================================
# 3.3.3 SPECIALIZATION NORMALIZATION
# =========================================================

def normalize_specialization(
    value: Optional[str],
) -> tuple[Optional[str], NormalizationStatus]:

    if value is None or not str(value).strip():

        return None, NormalizationStatus.MISSING

    original = str(value).strip()

    key = clean_lookup_text(original)

    canonical = SPECIALIZATION_ALIASES.get(key)

    if canonical:

        return canonical, NormalizationStatus.NORMALIZED

    return original, NormalizationStatus.UNRECOGNIZED


# =========================================================
# 3.3.4 TECHNICAL SKILL NORMALIZATION
# =========================================================

def normalize_skill(
    value: Optional[str],
    source: SourceOrigin,
) -> Optional[NormalizedSkill]:

    if value is None or not str(value).strip():
        return None

    original = str(value).strip()

    canonical = SKILL_ALIASES.get(
        clean_lookup_text(original)
    )

    if canonical:

        return NormalizedSkill(
            original_name=original,
            normalized_name=canonical,
            status=NormalizationStatus.NORMALIZED,
            source=source,
        )

    return NormalizedSkill(
        original_name=original,
        normalized_name=original,
        status=NormalizationStatus.UNRECOGNIZED,
        source=source,
        warnings=[
            "No canonical alias is configured; original skill name was preserved."
        ],
    )


# =========================================================
# 3.3.5 ACADEMIC SCORE NORMALIZATION
# =========================================================

def normalize_academic_score(
    value: Any,
    metric: str = "cgpa",
    scale_maximum: Optional[float] = None,
    source: Optional[SourceOrigin] = None,
    semester: Optional[int] = None,
) -> NormalizedAcademicScore:

    original = "" if value is None else str(value).strip()

    metric_clean = metric.strip().casefold()

    source = source or SourceOrigin(
        document_type="unknown",
        field_path="unknown",
    )

    if value is None or original == "":

        return NormalizedAcademicScore(
            original_value=original,
            metric=metric_clean,
            status=NormalizationStatus.MISSING,
            source=source,
            semester=semester,
        )

    warnings = []

    parsed_value = None
    parsed_scale = scale_maximum

    if isinstance(value, (int, float)):

        parsed_value = float(value)

    else:

        text = original.replace(",", "")

        percent_match = re.search(
            r"(\d+(?:\.\d+)?)\s*%",
            text,
        )

        fraction_match = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:/|out of)\s*(\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )

        number_match = re.search(
            r"\d+(?:\.\d+)?",
            text,
        )

        if percent_match:

            parsed_value = float(percent_match.group(1))
            parsed_scale = 100.0
            metric_clean = "percentage"

        elif fraction_match:

            parsed_value = float(fraction_match.group(1))
            parsed_scale = float(fraction_match.group(2))

        elif number_match:

            parsed_value = float(number_match.group(0))

    # The existing extraction schema constrains CGPA and SGPA to 0-10.
    if parsed_scale is None and metric_clean in {"cgpa", "sgpa"}:

        parsed_scale = 10.0

        warnings.append(
            "Scale inferred as 10 from the existing extraction schema."
        )

    elif parsed_scale is None and metric_clean == "percentage":

        parsed_scale = 100.0

    if parsed_value is None:

        warnings.append("Could not parse the academic score.")

        status = NormalizationStatus.UNRECOGNIZED
        ratio = None

    elif parsed_scale is not None and parsed_value > parsed_scale:

        warnings.append(
            "Score exceeds the supplied or inferred scale maximum."
        )

        status = NormalizationStatus.UNRECOGNIZED
        ratio = None

    elif parsed_scale is not None:

        ratio = parsed_value / parsed_scale
        status = NormalizationStatus.NORMALIZED

    else:

        ratio = None
        status = NormalizationStatus.PARTIALLY_NORMALIZED

        warnings.append(
            "Score retained, but no scale was supplied; "
            "cross-scale comparison is unavailable."
        )

    return NormalizedAcademicScore(
        original_value=original,
        metric=metric_clean,
        value=parsed_value,
        scale_maximum=parsed_scale,
        normalized_ratio=ratio,
        semester=semester,
        status=status,
        source=source,
        warnings=warnings,
    )


# =========================================================
# 3.3.6 EXPERIENCE NORMALIZATION
# =========================================================

def _to_years(
    amount: float,
    unit: str,
) -> float:

    if unit.casefold().startswith(("month", "mo")):

        return amount / 12.0

    return amount


def normalize_experience_duration(
    duration: Optional[str],
    source: Optional[SourceOrigin] = None,
    role: Optional[str] = None,
    company: Optional[str] = None,
) -> NormalizedExperience:

    source = source or SourceOrigin(
        document_type="unknown",
        field_path="unknown",
    )

    original = (
        str(duration).strip()
        if duration is not None
        else None
    )

    if not original:

        return NormalizedExperience(
            role=role,
            company=company,
            original_duration=original,
            status=NormalizationStatus.MISSING,
            source=source,
        )

    text = original.casefold().replace(",", " ")

    # Example: 2-3 years or 2 to 3 years
    range_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*"
        r"(\d+(?:\.\d+)?)\s*"
        r"(years?|yrs?|months?|mos?)",
        text,
    )

    if range_match:

        unit = range_match.group(3)

        low = _to_years(
            float(range_match.group(1)),
            unit,
        )

        high = _to_years(
            float(range_match.group(2)),
            unit,
        )

        if high < low:

            return NormalizedExperience(
                role=role,
                company=company,
                original_duration=original,
                status=NormalizationStatus.UNRECOGNIZED,
                source=source,
                warnings=[
                    "Experience range has a maximum below its minimum."
                ],
            )

        return NormalizedExperience(
            role=role,
            company=company,
            original_duration=original,
            minimum_years=low,
            maximum_years=high,
            status=NormalizationStatus.NORMALIZED,
            source=source,
        )

    # Example: 2+ years
    plus_match = re.search(
        r"(\d+(?:\.\d+)?)\s*\+\s*"
        r"(years?|yrs?|months?|mos?)",
        text,
    )

    if plus_match:

        low = _to_years(
            float(plus_match.group(1)),
            plus_match.group(2),
        )

        return NormalizedExperience(
            role=role,
            company=company,
            original_duration=original,
            minimum_years=low,
            maximum_years=None,
            is_at_least=True,
            status=NormalizationStatus.NORMALIZED,
            source=source,
        )

    # Examples: 18 months, 1 year 6 months
    parts = re.findall(
        r"(\d+(?:\.\d+)?)\s*"
        r"(years?|yrs?|months?|mos?)",
        text,
    )

    if parts:

        total = sum(
            _to_years(float(amount), unit)
            for amount, unit in parts
        )

        return NormalizedExperience(
            role=role,
            company=company,
            original_duration=original,
            minimum_years=total,
            maximum_years=total,
            status=NormalizationStatus.NORMALIZED,
            source=source,
        )

    return NormalizedExperience(
        role=role,
        company=company,
        original_duration=original,
        status=NormalizationStatus.UNRECOGNIZED,
        source=source,
        warnings=[
            "Could not interpret the experience duration; "
            "original text was preserved."
        ],
    )


# =========================================================
# 3.3.7 PROFESSIONAL CERTIFICATION NORMALIZATION
# =========================================================

def normalize_certification_name(
    value: Optional[str],
    source: Optional[SourceOrigin] = None,
) -> Optional[NormalizedCertification]:

    if value is None or not str(value).strip():
        return None

    original = str(value).strip()

    canonical = CERTIFICATION_ALIASES.get(
        clean_lookup_text(original)
    )

    source = source or SourceOrigin(
        document_type="unknown",
        field_path="unknown",
    )

    if canonical:

        return NormalizedCertification(
            original_name=original,
            normalized_name=canonical,
            status=NormalizationStatus.NORMALIZED,
            source=source,
        )

    return NormalizedCertification(
        original_name=original,
        normalized_name=original,
        status=NormalizationStatus.UNRECOGNIZED,
        source=source,
        warnings=[
            "No canonical certification alias is configured; "
            "original name was preserved."
        ],
    )


# =========================================================
# COMPLETE CANDIDATE QUALIFICATION PROFILE
# =========================================================

def normalize_candidate_qualifications(
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
) -> CandidateQualificationProfile:

    documents = {
        "resume": resume_document,
        "transcript": transcript_document,
        "certificate": certificate_document,
    }

    parts = {
        kind: _as_document_parts(document)
        for kind, document in documents.items()
        if document is not None
    }

    metadata = {
        kind: item[0]
        for kind, item in parts.items()
    }

    data = {
        kind: item[1]
        for kind, item in parts.items()
    }

    candidate_ids = {
        item.get("candidate_id")
        for item in metadata.values()
        if item.get("candidate_id")
    }

    warnings = []

    if len(candidate_ids) > 1:

        warnings.append(
            "Input documents contain different candidate_id values."
        )

    candidate_id = next(iter(candidate_ids), None)

    candidate_name = next(
        (
            document.get("candidate_name")
            for document in data.values()
            if document.get("candidate_name")
        ),
        None,
    )

    # -----------------------------------------------------
    # EDUCATION
    # -----------------------------------------------------

    education_records = []

    def add_education(
        degree,
        institution,
        graduation_year,
        kind,
        field_path,
    ):

        if not degree:
            return

        normalized = normalize_degree(degree)

        src = _source(
            metadata.get(kind, {}),
            kind,
            field_path,
        )

        identity = (
            (normalized["normalized_degree"] or "").casefold(),
            (normalized["normalized_specialization"] or "").casefold(),
            (institution or "").casefold(),
            graduation_year,
        )

        # Same qualification appearing in multiple documents
        # becomes one education record with multiple sources.
        for existing, existing_identity in education_records:

            if existing_identity == identity:

                existing.sources.append(src)
                return

        record = NormalizedEducation(
            **normalized,
            institution=institution,
            graduation_year=graduation_year,
            sources=[src],
        )

        education_records.append(
            (record, identity)
        )

    resume_data = data.get("resume", {})

    for index, item in enumerate(
        resume_data.get("education", []) or []
    ):

        if isinstance(item, dict):

            add_education(
                item.get("degree"),
                item.get("institution"),
                item.get("graduation_year"),
                "resume",
                f"data.education[{index}].degree",
            )

    for kind in ("transcript", "certificate"):

        document = data.get(kind, {})

        if document.get("degree"):

            add_education(
                document.get("degree"),
                document.get("institution"),
                document.get("graduation_year"),
                kind,
                "data.degree",
            )

    # -----------------------------------------------------
    # ACADEMIC SCORES
    # -----------------------------------------------------

    academic_scores = []

    # Resume CGPA
    for index, item in enumerate(
        resume_data.get("education", []) or []
    ):

        if isinstance(item, dict) and item.get("cgpa") is not None:

            academic_scores.append(
                normalize_academic_score(
                    item["cgpa"],
                    "cgpa",
                    10.0,
                    _source(
                        metadata.get("resume", {}),
                        "resume",
                        f"data.education[{index}].cgpa",
                    ),
                )
            )

    # Transcript CGPA
    transcript_data = data.get("transcript", {})

    if transcript_data.get("cgpa") is not None:

        academic_scores.append(
            normalize_academic_score(
                transcript_data["cgpa"],
                "cgpa",
                transcript_data.get("cgpa_scale"),
                _source(
                    metadata.get("transcript", {}),
                    "transcript",
                    "data.cgpa",
                ),
            )
        )

    # Semester SGPA
    for index, semester in enumerate(
        transcript_data.get("semester_results", []) or []
    ):

        if (
            isinstance(semester, dict)
            and semester.get("sgpa") is not None
        ):

            academic_scores.append(
                normalize_academic_score(
                    semester["sgpa"],
                    "sgpa",
                    10.0,
                    _source(
                        metadata.get("transcript", {}),
                        "transcript",
                        f"data.semester_results[{index}].sgpa",
                    ),
                    semester=semester.get("semester"),
                )
            )

    # -----------------------------------------------------
    # TECHNICAL SKILLS
    # -----------------------------------------------------

    skills = []

    for index, skill in enumerate(
        resume_data.get("skills", []) or []
    ):

        item = normalize_skill(
            skill,
            _source(
                metadata.get("resume", {}),
                "resume",
                f"data.skills[{index}]",
            ),
        )

        if item:
            skills.append(item)

    # Technologies used in projects
    for index, project in enumerate(
        resume_data.get("projects", []) or []
    ):

        if not isinstance(project, dict):
            continue

        for tech_index, technology in enumerate(
            project.get("technologies", []) or []
        ):

            item = normalize_skill(
                technology,
                _source(
                    metadata.get("resume", {}),
                    "resume",
                    f"data.projects[{index}].technologies[{tech_index}]",
                ),
            )

            if item:
                skills.append(item)

    # -----------------------------------------------------
    # WORK EXPERIENCE
    # -----------------------------------------------------

    experience = []

    for index, item in enumerate(
        resume_data.get("experience", []) or []
    ):

        if isinstance(item, dict):

            experience.append(
                normalize_experience_duration(
                    item.get("duration"),
                    _source(
                        metadata.get("resume", {}),
                        "resume",
                        f"data.experience[{index}].duration",
                    ),
                    role=item.get("role"),
                    company=item.get("company"),
                )
            )

    # -----------------------------------------------------
    # PROFESSIONAL CERTIFICATIONS
    # -----------------------------------------------------

    certifications = []

    for index, name in enumerate(
        resume_data.get("certifications", []) or []
    ):

        item = normalize_certification_name(
            name,
            _source(
                metadata.get("resume", {}),
                "resume",
                f"data.certifications[{index}]",
            ),
        )

        if item:
            certifications.append(item)

    # Degree certificates are academic evidence, not
    # professional certifications.
    if (
        not certifications
        and data.get("certificate", {}).get("degree")
    ):

        warnings.append(
            "The certificate input is an academic degree certificate, "
            "not a professional certification. It was represented under "
            "education; no professional certification was present "
            "in the supplied resume data."
        )

    # -----------------------------------------------------
    # FINAL PROFILE
    # -----------------------------------------------------

    return CandidateQualificationProfile(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        education=[
            record
            for record, _ in education_records
        ],
        skills=skills,
        academic_scores=academic_scores,
        experience=experience,
        certifications=certifications,
        source_document_types=list(parts.keys()),
        warnings=warnings,
    )
