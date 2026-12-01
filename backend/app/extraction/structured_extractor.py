
import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from backend.app.extraction.schemas import (
    SCHEMA_BY_TYPE,
    ProjectRecord,
)


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_DIR = (
    PROJECT_ROOT / "data" / "processed" / "ingestion"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "extraction"
)

DOCUMENT_TYPES = [
    "resume",
    "transcript",
    "certificate",
]

load_dotenv(PROJECT_ROOT / ".env")


# =========================================================
# STRUCTURED DOCUMENT EXTRACTOR
# =========================================================

class StructuredDocumentExtractor:
    """
    Extract structured fields from resumes, transcripts,
    and degree certificates using OpenRouter and Pydantic.

    Includes:
    1. LLM-based structured extraction.
    2. Deterministic project-title extraction fallback.
    3. Exact source-field correction for labelled fields.
    """

    def __init__(self):

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. "
                "Add it to the project root .env file."
            )

        model_name = os.getenv(
            "OPENROUTER_MODEL",
            "openai/gpt-4o-mini",
        )

        self.llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
            timeout=120,
            max_retries=2,
        )

    # =====================================================
    # STEP 1: LOAD EXTRACTED DOCUMENT TEXT
    # =====================================================

    @staticmethod
    def load_document_text(json_path: Path) -> str:
        """Read extracted page text from ingestion JSON."""

        with open(
            json_path,
            "r",
            encoding="utf-8",
        ) as file:

            document = json.load(file)

        pages = document.get("pages", [])

        page_texts = [
            page.get("text", "")
            for page in pages
            if page.get("text")
        ]

        text = "\n\n".join(page_texts).strip()

        if not text:
            raise ValueError(
                f"No extracted text found in {json_path.name}"
            )

        return text

    # =====================================================
    # STEP 2: DETERMINISTIC PROJECT EXTRACTION
    # =====================================================

    @staticmethod
    def extract_projects_from_text(
        document_text: str,
    ) -> list[ProjectRecord]:
        """
        Extract project titles from explicitly labelled
        project sections.

        Does not invent or infer project names.
        """

        lines = [
            line.strip()
            for line in document_text.splitlines()
            if line.strip()
        ]

        project_headings = {
            "academic projects",
            "projects",
            "personal projects",
        }

        stopping_headings = {
            "personal information",
            "education",
            "technical skills",
            "skills",
            "experience",
            "work experience",
            "professional experience",
            "application details",
            "certifications",
            "achievements",
            "publications",
            "internships",
            "contact information",
        }

        projects = []
        inside_project_section = False

        for line in lines:

            normalized = (
                line.strip()
                .lower()
                .rstrip(":")
                .strip()
            )

            # Detect project section heading.
            if normalized in project_headings:
                inside_project_section = True
                continue

            # Stop at the next known section.
            if normalized in stopping_headings:
                if inside_project_section:
                    break

            if not inside_project_section:
                continue

            # Remove common bullet and numbering prefixes.
            title = re.sub(
                r"^(?:[-*•]|\d+[.)])\s*",
                "",
                line,
            ).strip()

            if not title:
                continue

            # Ignore labelled metadata lines.
            if ":" in title:
                continue

            # Ignore headings that are not project titles.
            if title.lower() in stopping_headings:
                break

            projects.append(
                ProjectRecord(
                    title=title,
                    description=None,
                    technologies=[],
                )
            )

        return projects

    # =====================================================
    # STEP 3: EXACT LABELLED SOURCE VALUE EXTRACTION
    # =====================================================

    @staticmethod
    def extract_labelled_value(
        document_text: str,
        label: str,
    ) -> str | None:
        """
        Extract an exact value from an explicitly labelled
        source line.

        Example:
            Degree: B.E. Computer Science

        Returns the original value without modifying its
        internal spacing or wording.
        """

        pattern = (
            rf"(?im)^\s*{re.escape(label)}\s*:\s*(.*?)\s*$"
        )

        match = re.search(pattern, document_text)

        if match:
            value = match.group(1).strip()
            return value if value else None

        return None

    # =====================================================
    # STEP 4: LLM STRUCTURED EXTRACTION
    # =====================================================

    def extract(
        self,
        document_text: str,
        document_type: str,
    ):
        """Extract fields using LLM and validate with Pydantic."""

        if document_type not in SCHEMA_BY_TYPE:
            raise ValueError(
                f"Unsupported document type: {document_type}"
            )

        schema = SCHEMA_BY_TYPE[document_type]

        structured_llm = self.llm.with_structured_output(
            schema,
            method="function_calling",
        )

        system_prompt = f"""
You are a document information extraction system.

Your task is to extract information from a {document_type}.

GENERAL RULES:

1. Extract only information explicitly present in the document.
2. Never invent, assume, or infer missing information.
3. If a scalar field is missing, return null.
4. For numerical CGPA and SGPA values, return numbers.
5. Do not convert grades or calculate missing CGPA values.
6. Preserve the original meaning of names, degrees,
   institutions, and other document information.
7. Include only information supported by the document.
8. Do not silently correct conflicting document values.
9. Do not add fields outside the supplied schema.
10. Preserve exact spelling, punctuation, and spacing
    wherever possible.

PROJECT EXTRACTION RULES (FOR RESUMES):

1. Carefully inspect sections named:
   - Academic Projects
   - Projects
   - Personal Projects

2. Extract every explicitly listed project title.

3. A project title must be extracted even when
   no description or technologies are provided.

4. Do not require a project description to extract
   its title.

5. Preserve project titles as written.

6. Do not confuse technical skills with project titles.

7. Return an empty projects list only when no
   project entries are present in the document.

The output must conform to the supplied
structured Pydantic schema.
"""

        result = structured_llm.invoke([
            (
                "system",
                system_prompt,
            ),
            (
                "human",
                "Extract the structured information "
                "from this document:\n\n"
                + document_text,
            ),
        ])

        # Validate the LLM response.
        if not isinstance(result, schema):
            result = schema.model_validate(result)

        # =================================================
        # STEP 5: EXACT SOURCE FIELD CORRECTION
        # =================================================

        if document_type == "resume":

            source_degree = self.extract_labelled_value(
                document_text,
                "Degree",
            )

            if source_degree and result.education:

                result.education[0].degree = source_degree

                print(
                    "Degree field verified against "
                    "the original document."
                )

        # =================================================
        # STEP 6: PROJECT EXTRACTION FALLBACK
        # =================================================

        if document_type == "resume":

            if not result.projects:

                recovered_projects = (
                    self.extract_projects_from_text(
                        document_text
                    )
                )

                if recovered_projects:

                    result.projects = recovered_projects

                    print(
                        f"Recovered {len(recovered_projects)} "
                        "project titles using deterministic "
                        "section extraction."
                    )

        return result

    # =====================================================
    # STEP 7: PROCESS AND SAVE ONE DOCUMENT
    # =====================================================

    def process_document(
        self,
        candidate_id: str,
        document_type: str,
    ) -> dict:
        """Process one candidate document and save JSON."""

        input_folder = INGESTION_DIR / document_type

        matching_files = list(
            input_folder.glob(
                f"{candidate_id}*.json"
            )
        )

        if len(matching_files) == 0:
            raise FileNotFoundError(
                f"No ingestion JSON found for "
                f"{candidate_id} under {input_folder}"
            )

        if len(matching_files) > 1:
            raise ValueError(
                f"Multiple ingestion JSON files found "
                f"for {candidate_id}: {matching_files}"
            )

        input_path = matching_files[0]

        document_text = self.load_document_text(
            input_path
        )

        extracted_data = self.extract(
            document_text=document_text,
            document_type=document_type,
        )

        output_folder = OUTPUT_DIR / document_type

        output_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_folder
            / f"{candidate_id}_{document_type}_structured.json"
        )

        # Record the extraction methods used.
        extraction_methods = [
            "OpenRouter",
            "LangChain",
            "Pydantic",
        ]

        if document_type == "resume":
            extraction_methods.extend([
                "deterministic source-field correction",
                "deterministic project fallback",
            ])

        result = {
            "metadata": {
                "candidate_id": candidate_id,
                "document_type": document_type,
                "source_file": input_path.name,
                "extraction_method": " + ".join(
                    extraction_methods
                ),
                "model": os.getenv(
                    "OPENROUTER_MODEL",
                    "openai/gpt-4o-mini",
                ),
                "extracted_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            },

            "data": extracted_data.model_dump(
                mode="json"
            ),
        }

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
            )

        return {
            "document_type": document_type,
            "input_file": input_path.name,
            "output_file": str(output_path),
            "status": "SUCCESS",
            "data": extracted_data.model_dump(
                mode="json"
            ),
        }


# =========================================================
# COMMAND LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "HireVerify AI - "
            "Structured Document Extraction"
        )
    )

    parser.add_argument(
        "--candidate-id",
        required=True,
        help="Candidate ID, for example CAND0001",
    )

    parser.add_argument(
        "--document-type",
        choices=DOCUMENT_TYPES,
        help=(
            "Optional: process only one document type"
        ),
    )

    args = parser.parse_args()

    document_types = (
        [args.document_type]
        if args.document_type
        else DOCUMENT_TYPES
    )

    print("=" * 65)
    print(
        "HIREVERIFY AI - STRUCTURED DOCUMENT EXTRACTION"
    )
    print("=" * 65)

    extractor = StructuredDocumentExtractor()

    successful = 0
    failed = 0

    for document_type in document_types:

        print(
            f"\nProcessing {document_type.upper()}..."
        )

        try:

            result = extractor.process_document(
                candidate_id=args.candidate_id,
                document_type=document_type,
            )

            successful += 1

            print("Status      : SUCCESS")
            print("Input       :", result["input_file"])
            print("Output      :", result["output_file"])

            print("Extracted fields:")

            print(
                json.dumps(
                    result["data"],
                    indent=2,
                    ensure_ascii=False,
                )
            )

        except Exception as error:

            failed += 1

            print("Status      : FAILED")
            print("Error       :", str(error))

    print("\n" + "=" * 65)
    print("EXTRACTION SUMMARY")
    print("=" * 65)

    print("Successful :", successful)
    print("Failed     :", failed)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
