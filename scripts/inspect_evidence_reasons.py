
import json
from pathlib import Path

files = [
    "data/processed/evidence/resume/CAND0001_resume_evidence.json",
    "data/processed/evidence/transcript/CAND0001_transcript_evidence.json",
    "data/processed/evidence/certificate/CAND0001_certificate_evidence.json",
]

for file_path in files:

    path = Path(file_path)
    report = json.loads(path.read_text(encoding="utf-8"))

    print("\n" + "=" * 65)
    print(path.name)
    print("=" * 65)

    for record in report["records"]:

        print(
            f'{record["field_name"]:<40} '
            f'{record["status"]:<12} '
            f'{record.get("reason")}'
        )
