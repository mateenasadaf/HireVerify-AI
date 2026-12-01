import pytest

from backend.app.qualification.requirement_categories import (
    RequirementCategory,
    RequirementPriority,
    CATEGORY_DESCRIPTIONS,
    TASK_CATEGORY_MAP,
    get_all_categories,
    get_all_priorities,
    get_category_description,
    get_category_for_task,
)


def test_all_requirement_categories_are_defined():
    assert len(get_all_categories()) == 6


def test_all_requirement_priorities_are_defined():
    assert len(get_all_priorities()) == 3


@pytest.mark.parametrize(
    "category",
    [
        RequirementCategory.EDUCATION,
        RequirementCategory.DEGREE_SPECIALIZATION,
        RequirementCategory.ACADEMIC_PERFORMANCE,
        RequirementCategory.TECHNICAL_SKILL,
        RequirementCategory.CERTIFICATION,
        RequirementCategory.EXPERIENCE,
    ],
)
def test_every_category_has_a_description(category):
    assert category in CATEGORY_DESCRIPTIONS
    assert get_category_description(category)


def test_mandatory_priority_value():
    assert RequirementPriority.MANDATORY.value == "mandatory"


def test_preferred_priority_value():
    assert RequirementPriority.PREFERRED.value == "preferred"


def test_unspecified_priority_value():
    assert RequirementPriority.UNSPECIFIED.value == "unspecified"


@pytest.mark.parametrize(
    "task_number, expected_category",
    [
        ("3.2.2", RequirementCategory.EDUCATION),
        ("3.2.3", RequirementCategory.DEGREE_SPECIALIZATION),
        ("3.2.4", RequirementCategory.ACADEMIC_PERFORMANCE),
        ("3.2.5", RequirementCategory.TECHNICAL_SKILL),
        ("3.2.6", RequirementCategory.TECHNICAL_SKILL),
        ("3.2.7", RequirementCategory.CERTIFICATION),
        ("3.2.8", RequirementCategory.EXPERIENCE),
    ],
)
def test_task_category_mapping(task_number, expected_category):
    assert get_category_for_task(task_number) == expected_category


def test_unknown_task_number_is_rejected():
    with pytest.raises(ValueError):
        get_category_for_task("3.2.99")


def test_invalid_category_is_rejected():
    with pytest.raises(ValueError):
        get_category_description("invalid")