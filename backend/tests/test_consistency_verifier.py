import pytest

from backend.app.qualification.consistency import (
    compare_candidate_documents,
    ConsistencyStatus,
)


def make_document(document_type, data, candidate_id="CAND0001"):
    return {
        "metadata": {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "source_file": f"{document_type}.json",
        },
        "data": data,
    }


@pytest.fixture
def matching_documents():
    return {
        "resume": make_document(
            "resume",
            {
                "candidate_name": "Rohan Sharma",
                "education": [
                    {
                        "degree": "B.E. Computer Science",
                        "institution": "Example University",
                        "graduation_year": 2025,
                        "cgpa": 8.5,
                    }
                ],
            },
        ),
        "transcript": make_document(
            "transcript",
            {
                "candidate_name": "Rohan Sharma",
                "degree": "Bachelor of Engineering in Computer Science",
                "institution": "Example University",
                "graduation_year": 2025,
                "cgpa": 8.5,
                "cgpa_scale": 10.0,
                "semester_results": [
                    {"semester": 1, "sgpa": 9.0}
                ],
            },
        ),
        "certificate": make_document(
            "certificate",
            {
                "candidate_name": "Rohan Sharma",
                "degree": "B.E. Computer Science",
                "institution": "Example University",
                "graduation_year": 2025,
            },
        ),
    }


def test_all_five_comparisons_are_consistent(matching_documents):
    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert set(results) == {
        "candidate_name",
        "degree",
        "institution",
        "graduation_year",
        "cgpa",
    }

    for result in results.values():
        assert result.status == ConsistencyStatus.CONSISTENT


def test_candidate_name_mismatch(matching_documents):
    matching_documents["certificate"]["data"]["candidate_name"] = (
        "Rahul Sharma"
    )

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["candidate_name"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_degree_mismatch(matching_documents):
    matching_documents["certificate"]["data"]["degree"] = (
        "Bachelor of Science in Physics"
    )

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["degree"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_degree_aliases_are_compared_using_existing_normalizer(
    matching_documents,
):
    matching_documents["certificate"]["data"]["degree"] = (
        "Bachelor of Engineering in Computer Science"
    )

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["degree"].status
        == ConsistencyStatus.CONSISTENT
    )


def test_institution_mismatch(matching_documents):
    matching_documents["transcript"]["data"]["institution"] = (
        "Another University"
    )

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["institution"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_graduation_year_mismatch(matching_documents):
    matching_documents["certificate"]["data"]["graduation_year"] = 2024

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["graduation_year"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_cgpa_mismatch(matching_documents):
    matching_documents["transcript"]["data"]["cgpa"] = 7.5

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["cgpa"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_equivalent_cgpa_on_different_scales_is_consistent(
    matching_documents,
):
    matching_documents["transcript"]["data"]["cgpa"] = 3.4
    matching_documents["transcript"]["data"]["cgpa_scale"] = 4.0

    matching_documents["resume"]["data"]["education"][0]["cgpa"] = 8.5

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["cgpa"].status
        == ConsistencyStatus.CONSISTENT
    )


def test_missing_values_are_not_reported_as_mismatches():
    resume = make_document(
        "resume",
        {"candidate_name": "Rohan Sharma"},
    )

    results = compare_candidate_documents(
        resume_document=resume,
    )

    for result in results.values():
        assert result.status == ConsistencyStatus.NOT_ASSESSED


def test_sgpa_is_not_compared_with_cgpa(matching_documents):
    matching_documents["transcript"]["data"].pop("cgpa")

    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    assert (
        results["cgpa"].status
        == ConsistencyStatus.NOT_ASSESSED
    )


def test_original_values_are_preserved(matching_documents):
    results = compare_candidate_documents(**{
        f"{key}_document": value
        for key, value in matching_documents.items()
    })

    values = results["candidate_name"].compared_values

    assert [item.value for item in values] == [
        "Rohan Sharma",
        "Rohan Sharma",
        "Rohan Sharma",
    ]
def test_candidate_names_ignore_case_and_punctuation():
    resume = make_document(
        "resume",
        {"candidate_name": "ROHAN SHARMA"},
    )

    transcript = make_document(
        "transcript",
        {"candidate_name": "Rohan-Sharma"},
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        result["candidate_name"].status
        == ConsistencyStatus.CONSISTENT
    )


def test_institution_abbreviations_are_normalized():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "institution": "ABC Univ.",
                    "degree": "B.E.",
                    "graduation_year": 2025,
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "institution": "ABC University",
            "degree": "B.E.",
            "graduation_year": 2025,
        },
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        result["institution"].status
        == ConsistencyStatus.CONSISTENT
    )


def test_institution_engineering_abbreviation_is_normalized():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "institution": "ABC Engg College",
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "institution": "ABC Engineering College",
        },
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        result["institution"].status
        == ConsistencyStatus.CONSISTENT
    )


def test_different_institutions_are_not_fuzzy_matched():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "institution": "ABC University",
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "institution": "XYZ University",
        },
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        result["institution"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_graduation_year_decimal_format_is_normalized():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "graduation_year": "2025.0",
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "graduation_year": 2025,
        },
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        result["graduation_year"].status
        == ConsistencyStatus.CONSISTENT
    )


def test_ambiguous_graduation_year_range_is_not_guessed():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "graduation_year": "2024-25",
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "graduation_year": 2025,
        },
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        result["graduation_year"].status
        == ConsistencyStatus.INCONSISTENT
    )


def test_original_values_are_preserved_after_normalization():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "institution": "ABC Univ.",
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "institution": "ABC University",
        },
    )

    result = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    original_values = [
        item.value
        for item in result["institution"].compared_values
    ]

    assert original_values == [
        "ABC Univ.",
        "ABC University",
    ]


def test_missing_document_is_reported_in_warnings(matching_documents):
    results = compare_candidate_documents(
        resume_document=matching_documents["resume"],
        transcript_document=matching_documents["transcript"],
    )

    result = results["candidate_name"]

    assert result.status == ConsistencyStatus.CONSISTENT
    assert any(
        "Certificate document was not supplied" in warning
        for warning in result.warnings
    )


def test_missing_field_is_reported_without_false_mismatch():
    resume = make_document(
        "resume",
        {"candidate_name": "Rohan Sharma"},
    )

    transcript = make_document(
        "transcript",
        {"candidate_name": "Rohan Sharma"},
    )

    certificate = make_document(
        "certificate",
        {"degree": "B.E."},
    )

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
        certificate_document=certificate,
    )

    result = results["candidate_name"]

    assert result.status == ConsistencyStatus.CONSISTENT
    assert any(
        "candidate_name was missing" in warning
        for warning in result.warnings
    )


def test_missing_cgpa_is_reported():
    resume = make_document(
        "resume",
        {
            "education": [
                {"degree": "B.E.", "cgpa": 8.5}
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "degree": "B.E.",
            "cgpa": None,
        },
    )

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    result = results["cgpa"]

    assert result.status == ConsistencyStatus.NOT_ASSESSED
    assert any(
        "cgpa was missing" in warning
        for warning in result.warnings
    )


def test_missing_document_does_not_create_inconsistency():
    resume = make_document(
        "resume",
        {"candidate_name": "Rohan Sharma"},
    )

    transcript = make_document(
        "transcript",
        {"candidate_name": "Rohan Sharma"},
    )

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        results["candidate_name"].status
        == ConsistencyStatus.CONSISTENT
    )
    assert (
        results["candidate_name"].warnings
    )

def test_candidate_name_comparison_attaches_both_source_references():
    resume = make_document(
        "resume",
        {"candidate_name": "Rohan Sharma"},
    )
    transcript = make_document(
        "transcript",
        {"candidate_name": "Rohan Sharma"},
    )

    resume["metadata"]["source_file"] = "CAND0001_resume.pdf"
    transcript["metadata"]["source_file"] = "CAND0001_transcript.pdf"

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    compared_values = results["candidate_name"].compared_values

    assert len(compared_values) == 2

    resume_value = next(
        item for item in compared_values
        if item.document_type == "resume"
    )
    transcript_value = next(
        item for item in compared_values
        if item.document_type == "transcript"
    )

    assert resume_value.source is not None
    assert resume_value.source.source_file == "CAND0001_resume.pdf"
    assert resume_value.source.field_path == "data.candidate_name"
    assert resume_value.source.source_text == "Rohan Sharma"

    assert transcript_value.source is not None
    assert transcript_value.source.source_file == "CAND0001_transcript.pdf"
    assert transcript_value.source.field_path == "data.candidate_name"


def test_education_comparison_attaches_correct_field_paths():
    resume = make_document(
        "resume",
        {
            "education": [
                {
                    "degree": "B.E.",
                    "institution": "Example University",
                    "graduation_year": 2025,
                }
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "degree": "B.E.",
            "institution": "Example University",
            "graduation_year": 2025,
        },
    )

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    degree_values = results["degree"].compared_values

    assert len(degree_values) == 2

    resume_value = next(
        item for item in degree_values
        if item.document_type == "resume"
    )
    transcript_value = next(
        item for item in degree_values
        if item.document_type == "transcript"
    )

    assert resume_value.source.field_path == "data.education[0].degree"
    assert transcript_value.source.field_path == "data.degree"


def test_inconsistent_result_preserves_sources_from_both_documents():
    resume = make_document(
        "resume",
        {"candidate_name": "Rohan Sharma"},
    )

    transcript = make_document(
        "transcript",
        {"candidate_name": "Rahul Sharma"},
    )

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    result = results["candidate_name"]

    assert result.status == ConsistencyStatus.INCONSISTENT
    assert len(result.compared_values) == 2

    for compared_value in result.compared_values:
        assert compared_value.source is not None
        assert compared_value.source.document_type == (
            compared_value.document_type
        )
        assert compared_value.source.field_path == "data.candidate_name"


def test_cgpa_comparison_attaches_source_references():
    resume = make_document(
        "resume",
        {
            "education": [
                {"degree": "B.E.", "cgpa": 8.5}
            ]
        },
    )

    transcript = make_document(
        "transcript",
        {
            "degree": "B.E.",
            "cgpa": 8.5,
            "cgpa_scale": 10,
        },
    )

    results = compare_candidate_documents(
        resume_document=resume,
        transcript_document=transcript,
    )

    compared_values = results["cgpa"].compared_values

    assert len(compared_values) == 2

    resume_value = next(
        item for item in compared_values
        if item.document_type == "resume"
    )
    transcript_value = next(
        item for item in compared_values
        if item.document_type == "transcript"
    )

    assert resume_value.source.field_path == (
        "data.education[0].cgpa"
    )
    assert transcript_value.source.field_path == "data.cgpa"
