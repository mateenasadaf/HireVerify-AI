import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import json
from pathlib import Path

from backend.app.qualification.education_requirement_extractor import (
    extract_education_requirements,
)
from backend.app.qualification.degree_requirement_extractor import (
    extract_degree_requirements,
)
from backend.app.qualification.academic_requirement_extractor import (
    extract_academic_requirements,
)
from backend.app.qualification.technical_skill_extractor import (
    extract_technical_skills,
)
from backend.app.qualification.certification_requirement_extractor import (
    extract_certification_requirements,
)
from backend.app.qualification.experience_requirement_extractor import (
    extract_experience_requirements,
)
from backend.app.qualification.requirement_validator import (
    validate_job_requirements,
)
from backend.app.qualification.requirement_priority_separator import (
    separate_requirement_priorities,
)

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ingestion"
    / "job_descriptions"
)


def process_job_description(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        job_document = json.load(file)

    job_id = job_document.get("job_id", file_path.stem)

    print("\n" + "=" * 65)
    print(f"PROCESSING JOB: {job_id}")
    print("=" * 65)

    # Run all six requirement extractors.
    education = extract_education_requirements(job_document)

    degrees = extract_degree_requirements(job_document)

    academic = extract_academic_requirements(job_document)

    technical = extract_technical_skills(job_document)

    certifications = extract_certification_requirements(job_document)

    experience = extract_experience_requirements(job_document)

    extraction_results = [
        education,
        degrees,
        academic,
        technical,
        certifications,
        experience,
    ]

    # Validate all extractor outputs together.
    validation = validate_job_requirements(
        *extraction_results
    )

    print("\nVALIDATION RESULT")
    print("-" * 40)
    print("Job ID:", validation.get("job_id"))
    print("Status:", validation.get("status"))
    print("Valid:", validation.get("is_valid"))

    print("\nErrors:")
    if validation.get("errors"):
        for error in validation["errors"]:
            print("-", error)
    else:
        print("None")

    print("\nWarnings:")
    if validation.get("warnings"):
        for warning in validation["warnings"]:
            print("-", warning)
    else:
        print("None")

    print("\nValidation Summary:")
    print(
        json.dumps(
            validation.get("summary", {}),
            indent=4
        )
    )

    # Separate mandatory, preferred and unspecified requirements.
    separated = separate_requirement_priorities(
        *extraction_results
    )

    print("\nPRIORITY SEPARATION")
    print("-" * 40)
    print(
        json.dumps(
            separated,
            indent=4,
            default=str
        )
    )

    return validation


def main():

    job_files = sorted(INPUT_DIR.glob("JOB*.json"))

    if not job_files:
        print("No processed job description JSON files found.")
        return

    print("HIREVERIFY AI - REQUIREMENT VALIDATION")
    print("Job descriptions found:", len(job_files))

    results = []

    for file_path in job_files:
        try:
            validation = process_job_description(file_path)
            results.append(validation)

        except Exception as error:
            print(
                f"\nERROR processing {file_path.name}: {error}"
            )

    valid_jobs = sum(
        1 for result in results
        if result.get("is_valid") is True
    )

    invalid_jobs = len(results) - valid_jobs

    print("\n" + "=" * 65)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 65)

    print("Total jobs processed:", len(results))
    print("Valid jobs:", valid_jobs)
    print("Invalid jobs:", invalid_jobs)

    print("\nJob-wise results:")

    for result in results:
        print(
            result.get("job_id"),
            "->",
            result.get("status"),
            "| Valid:",
            result.get("is_valid")
        )

    if len(results) == len(job_files) and valid_jobs == len(job_files):
        print("\nALL JOB DESCRIPTIONS PASSED VALIDATION.")

    else:
        print("\nSOME JOB DESCRIPTIONS NEED INVESTIGATION.")


if __name__ == "__main__":
    main()
