
import json
from pathlib import Path

files = [
    "data/processed/evidence/resume/CAND0001_resume_evidence.json",
    "data/processed/evidence/transcript/CAND0001_transcript_evidence.json",
    "data/processed/evidence/certificate/CAND0001_certificate_evidence.json",
]

for file_path in files:
    path = Path(file_path)

    print("\n" + "=" * 65)
    print(file_path)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    report = json.loads(path.read_text(encoding="utf-8"))

    print("Summary:")
    print(json.dumps(report["summary"], indent=2))

    print("\nIndividual fields:")

    for record in report["records"]:
        print(
            f'{record["field_name"]}: '
            f'{record["status"]} '
            f'(references: {len(record["evidence"])})'
        )
