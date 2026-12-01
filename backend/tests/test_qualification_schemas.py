
from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizationStatus,
    NormalizedSkill,
    SourceOrigin,
)


def test_empty_profile_uses_empty_collections():

    profile = CandidateQualificationProfile()

    assert profile.education == []
    assert profile.skills == []
    assert profile.academic_scores == []
    assert profile.experience == []
    assert profile.certifications == []


def test_source_origin_allows_unknown_page_number():

    source = SourceOrigin(
        document_type="resume",
        field_path="data.skills[0]",
    )

    assert source.page_number is None


def test_normalized_skill_schema():

    item = NormalizedSkill(
        original_name="ML",
        normalized_name="Machine Learning",
        status=NormalizationStatus.NORMALIZED,
        source=SourceOrigin(
            document_type="resume",
            field_path="data.skills[0]",
        ),
    )

    assert item.normalized_name == "Machine Learning"
