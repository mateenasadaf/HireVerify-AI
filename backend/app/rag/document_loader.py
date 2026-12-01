import csv
from pathlib import Path


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


class RegistryDocumentLoader:
    """Select supported, existing local files from source_registry.csv."""

    def __init__(self, knowledge_base_dir):
        self.knowledge_base_dir = Path(
            knowledge_base_dir
        ).resolve()

        self.registry_path = (
            self.knowledge_base_dir
            / "manifests"
            / "source_registry.csv"
        )

    def load_registry(self):
        """Read all records from the source registry."""

        if not self.registry_path.is_file():
            raise FileNotFoundError(
                f"Source registry not found: {self.registry_path}"
            )

        with self.registry_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            return list(csv.DictReader(file))

    def eligible_local_records(self):
        """
        Return eligible local documents and skipped-record reasons.

        Only existing PDF, TXT and DOCX files are selected.
        """

        eligible = []
        skipped = []

        for row in self.load_registry():

            source_id = (
                row.get("source_id") or ""
            ).strip()

            status = (
                row.get("current_status") or ""
            ).strip().upper()

            relative_path = (
                row.get("suggested_local_path") or ""
            ).strip()

            if not source_id or not relative_path:
                skipped.append(
                    (source_id, "NO_LOCAL_PATH")
                )
                continue

            # Exclude unverified leads.
            if (
                source_id.upper().startswith("HV-LEAD-")
                or "UNVERIFIED LEAD" in status
            ):
                skipped.append(
                    (source_id, "UNVERIFIED_LEAD")
                )
                continue

            # Exclude inactive records.
            if "REJECTED" in status or "ARCHIVED" in status:
                skipped.append(
                    (source_id, "INACTIVE_STATUS")
                )
                continue

            file_path = (
                self.knowledge_base_dir / relative_path
            ).resolve()

            # Prevent paths from escaping the knowledge-base directory.
            if self.knowledge_base_dir not in file_path.parents:
                skipped.append(
                    (source_id, "PATH_OUTSIDE_KNOWLEDGE_BASE")
                )
                continue

            # Check supported formats.
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                skipped.append(
                    (source_id, "UNSUPPORTED_FILE_TYPE")
                )
                continue

            # Check whether the file exists.
            if not file_path.is_file():
                skipped.append(
                    (source_id, "LOCAL_FILE_NOT_PRESENT")
                )
                continue

            row["_absolute_path"] = str(file_path)

            eligible.append(row)

        return eligible, skipped