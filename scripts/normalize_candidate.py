
import sys
import json
import argparse
from pathlib import Path


# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from backend.app.qualification.qualification_normalizer import (
    normalize_candidate_qualifications,
)


# =========================================================
# JSON LOADER
# =========================================================

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


# =========================================================
# MAIN
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Normalize candidate qualification data."
    )

    parser.add_argument(
        "--resume",
        required=True,
        help="Path to structured resume JSON.",
    )

    parser.add_argument(
        "--transcript",
        required=True,
        help="Path to structured transcript JSON.",
    )

    parser.add_argument(
        "--certificate",
        required=True,
        help="Path to structured degree certificate JSON.",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path.",
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # LOAD DOCUMENTS
    # -----------------------------------------------------

    print("\nHIREVERIFY AI")
    print("=" * 55)

    print("\nLoading candidate documents...")

    resume = load_json(args.resume)

    transcript = load_json(args.transcript)

    certificate = load_json(args.certificate)

    print("Resume loaded successfully.")
    print("Transcript loaded successfully.")
    print("Degree certificate loaded successfully.")

    # -----------------------------------------------------
    # NORMALIZE QUALIFICATIONS
    # -----------------------------------------------------

    print("\nStarting qualification normalization...")

    profile = normalize_candidate_qualifications(
        resume_document=resume,
        transcript_document=transcript,
        certificate_document=certificate,
    )

    # -----------------------------------------------------
    # OUTPUT PATH
    # -----------------------------------------------------

    if args.output:

        output_path = Path(args.output)

    else:

        candidate_id = profile.candidate_id or "UNKNOWN"

        output_path = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / "qualification"
            / f"{candidate_id}_qualification_profile.json"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # SAVE NORMALIZED PROFILE
    # -----------------------------------------------------

    output_path.write_text(
        json.dumps(
            profile.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 55)
    print("QUALIFICATION NORMALIZATION COMPLETED")
    print("=" * 55)

    print("Candidate ID:", profile.candidate_id)

    print("Candidate Name:", profile.candidate_name)

    print("Education Records:", len(profile.education))

    print("Technical Skills:", len(profile.skills))

    print("Academic Scores:", len(profile.academic_scores))

    print("Experience Records:", len(profile.experience))

    print("Professional Certifications:", len(profile.certifications))

    print("\nOutput saved to:")
    print(output_path.resolve())

    if profile.warnings:

        print("\nWarnings:")

        for warning in profile.warnings:

            print("-", warning)

    print("\nNormalization process finished.")


if __name__ == "__main__":

    main()
