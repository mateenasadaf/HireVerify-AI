"""
HireVerify AI - Job Requirement Categories

Defines the requirement taxonomy and priority classification
used by the job description extraction pipeline.

This module contains deterministic definitions only.
It does not extract requirements or call an LLM.
"""

from enum import Enum


class RequirementCategory(str, Enum):
    """Types of requirements that can appear in a job description."""

    EDUCATION = "education"
    DEGREE_SPECIALIZATION = "degree_specialization"
    ACADEMIC_PERFORMANCE = "academic_performance"
    TECHNICAL_SKILL = "technical_skill"
    CERTIFICATION = "certification"
    EXPERIENCE = "experience"


class RequirementPriority(str, Enum):
    """How strongly a job description expresses a requirement."""

    MANDATORY = "mandatory"
    PREFERRED = "preferred"
    UNSPECIFIED = "unspecified"


# Descriptions help keep the taxonomy consistent across extraction modules.
CATEGORY_DESCRIPTIONS = {
    RequirementCategory.EDUCATION: (
        "Minimum educational qualification or education level."
    ),
    RequirementCategory.DEGREE_SPECIALIZATION: (
        "Eligible degree titles, academic disciplines and specializations."
    ),
    RequirementCategory.ACADEMIC_PERFORMANCE: (
        "Minimum CGPA, GPA, percentage, grade or academic classification."
    ),
    RequirementCategory.TECHNICAL_SKILL: (
        "Programming languages, frameworks, tools, platforms and "
        "technical concepts."
    ),
    RequirementCategory.CERTIFICATION: (
        "Named professional, academic or technical certifications."
    ),
    RequirementCategory.EXPERIENCE: (
        "Required experience duration, roles, responsibilities or "
        "industry/domain experience."
    ),
}


# Connects the roadmap's extraction tasks to their categories.
TASK_CATEGORY_MAP = {
    "3.2.2": RequirementCategory.EDUCATION,
    "3.2.3": RequirementCategory.DEGREE_SPECIALIZATION,
    "3.2.4": RequirementCategory.ACADEMIC_PERFORMANCE,
    "3.2.5": RequirementCategory.TECHNICAL_SKILL,
    "3.2.6": RequirementCategory.TECHNICAL_SKILL,
    "3.2.7": RequirementCategory.CERTIFICATION,
    "3.2.8": RequirementCategory.EXPERIENCE,
}


def get_category_description(
    category: RequirementCategory,
) -> str:
    """Return the description for a requirement category."""

    if not isinstance(category, RequirementCategory):
        raise ValueError(
            f"Unsupported requirement category: {category}"
        )

    return CATEGORY_DESCRIPTIONS[category]


def get_category_for_task(
    task_number: str,
) -> RequirementCategory:
    """Return the category associated with a roadmap task."""

    try:
        return TASK_CATEGORY_MAP[task_number]
    except KeyError as exc:
        raise ValueError(
            f"Unknown requirement extraction task: {task_number}"
        ) from exc


def get_all_categories() -> list[RequirementCategory]:
    """Return all supported requirement categories."""

    return list(RequirementCategory)


def get_all_priorities() -> list[RequirementPriority]:
    """Return all supported requirement priorities."""

    return list(RequirementPriority)