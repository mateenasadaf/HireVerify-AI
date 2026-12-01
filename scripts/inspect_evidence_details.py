
import json
from pathlib import Path

files = [
    "data/processed/evidence/resume/CAND0001_resume_evidence.json",
    "data/processed/evidence/transcript/CAND0001_transcript_evidence.json",
]

for file_path in files:
    path = Path(file_path)
    report = json.loads(path.read_text(encoding="utf-8"))

    print("\n" + "=" * 75)
    print(path.name)
    print("=" * 75)

    for record in report["records"]:
        field = record["field_name"]

        if (
            field == "skills[0]"
            or field.startswith("semester_results[5]")
            or field.startswith("semester_results[6]")
            or field.startswith("semester_results[7]")
        ):
            print(f"\nField: {field}")
            print(f"Value: {record['value']}")
            print(f"Status: {record['status']}")

            for evidence in record["evidence"]:
                print(
                    f"Page {evidence['page_number']}: "
                    f"{evidence['source_text']}"
                )
