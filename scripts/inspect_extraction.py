
import json
from pathlib import Path

files = [
    "data/processed/extraction/resume/CAND0001_resume_structured.json",
    "data/processed/extraction/transcript/CAND0001_transcript_structured.json",
    "data/processed/extraction/certificate/CAND0001_certificate_structured.json",
]

for file_path in files:
    path = Path(file_path)

    print("\n" + "=" * 70)
    print(file_path)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    data = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(data, indent=2, ensure_ascii=False))
