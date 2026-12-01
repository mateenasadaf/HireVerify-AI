
from backend.app.qualification.consistency.discrepancy_schemas import (
    DiscrepancyCategory,
)


def test_all_discrepancy_categories_are_defined():
    expected_categories = {
        "name_mismatch",
        "degree_mismatch",
        "institution_mismatch",
        "graduation_year_mismatch",
        "cgpa_mismatch",
        "missing_document",
        "insufficient_evidence",
    }

    actual_categories = {
        category.value
        for category in DiscrepancyCategory
    }

    assert actual_categories == expected_categories


def test_discrepancy_categories_have_unique_values():
    values = [
        category.value
        for category in DiscrepancyCategory
    ]

    assert len(values) == len(set(values))


def test_discrepancy_category_is_string_enum():
    category = DiscrepancyCategory.NAME_MISMATCH

    assert isinstance(category, str)
    assert category == "name_mismatch"


def test_discrepancy_category_lookup():
    assert (
        DiscrepancyCategory("degree_mismatch")
        == DiscrepancyCategory.DEGREE_MISMATCH
    )


def test_all_seven_categories_are_available():
    assert len(DiscrepancyCategory) == 7
