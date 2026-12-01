from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from backend.app.agents.state_updates import create_initial_state
from backend.app.agents.document_extraction_agent import (
    run_document_extraction,
)
import backend.app.agents.document_extraction_agent as agent_module


class DummyExtraction(BaseModel):
    name: str


class FakeClassifier:
    def __init__(self, result=None):
        self.result = result or {
            "predicted_type": "resume",
            "classification_status": "CLASSIFIED",
            "confidence": 0.95,
            "scores": {"resume": 8},
            "evidence": [{"phrase": "technical skills", "weight": 3}],
            "reason": "Test classification",
        }

    def classify(self, text):
        return self.result


class FakeExtractor:
    def __init__(self, should_fail=False):
        self.should_fail = should_fail
        self.calls = []

    def process_document(self, candidate_id, document_type):
        self.calls.append((candidate_id, document_type))

        if self.should_fail:
            raise RuntimeError("Simulated extraction failure")

        return {
            "status": "SUCCESS",
            "input_file": f"{candidate_id}_{document_type}.json",
            "output_file": "test_output.json",
            "data": {"name": "Test Candidate"},
        }


class FakeEvidenceGenerator:
    def __init__(self, should_fail=False):
        self.should_fail = should_fail
        self.calls = []

    def generate(
        self,
        candidate_id,
        document_type,
        overwrite=False,
    ):
        self.calls.append(
            (candidate_id, document_type, overwrite)
        )

        if self.should_fail:
            raise RuntimeError("Simulated evidence failure")

        return SimpleNamespace(
            candidate_id=candidate_id,
            document_type=document_type,
            records=[],
            summary=SimpleNamespace(total_fields=1),
        )


def create_ingestion_file(
    tmp_path: Path,
    document_type="resume",
    candidate_id="CAND0001",
):
    folder = tmp_path / document_type
    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / f"{candidate_id}_{document_type}.json"

    file_path.write_text(
        '{"pages": [{"page_number": 1, "text": "Test document"}]}',
        encoding="utf-8",
    )

    return file_path


def create_state(file_path=None, document_type="resume"):
    documents = []

    if file_path:
        documents.append({
            "document_id": "DOC001",
            "candidate_id": "CAND0001",
            "file_name": file_path.name,
            "file_path": str(file_path),
            "document_type": document_type,
            "status": "ingested",
        })

    return create_initial_state(
        candidate_id="CAND0001",
        job_id="JOB001",
        documents=documents,
    )


def test_successful_extraction_updates_graph_state(
    tmp_path,
    monkeypatch,
):
    file_path = create_ingestion_file(tmp_path)

    monkeypatch.setitem(
        agent_module.SCHEMA_BY_TYPE,
        "resume",
        DummyExtraction,
    )

    extractor = FakeExtractor()
    evidence_generator = FakeEvidenceGenerator()

    state = create_state(file_path)

    updates = run_document_extraction(
        state,
        classifier=FakeClassifier(),
        extractor=extractor,
        evidence_generator=evidence_generator,
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document text",
    )

    assert updates["extraction"]["status"] == "completed"

    assert "DOC001" in updates["extraction"]["document_extractions"]
    assert "DOC001" in updates["extraction"]["evidence_reports"]

    extracted = updates["extraction"]["document_extractions"]["DOC001"]

    assert isinstance(extracted, DummyExtraction)
    assert extracted.name == "Test Candidate"

    assert updates["candidate"]["documents"][0]["status"] == "extracted"

    assert extractor.calls == [("CAND0001", "resume")]

    assert evidence_generator.calls == [
        ("CAND0001", "resume", True)
    ]


def test_uncertain_classification_skips_extraction_and_requests_review(
    tmp_path,
):
    file_path = create_ingestion_file(tmp_path)

    classifier = FakeClassifier({
        "predicted_type": "UNKNOWN",
        "classification_status": "UNCERTAIN",
        "confidence": 0.0,
        "scores": {},
        "evidence": [],
        "reason": "Insufficient classification evidence",
    })

    extractor = FakeExtractor()

    state = create_state(file_path)

    updates = run_document_extraction(
        state,
        classifier=classifier,
        extractor=extractor,
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Unclear document",
    )

    assert updates["extraction"]["status"] == "partial"
    assert "DOC001" in updates["extraction"]["skipped_document_ids"]

    assert extractor.calls == []

    assert updates["workflow"]["human_review_required"] is True
    assert updates["workflow"]["human_review_status"] == "pending"


def test_declared_and_classified_type_conflict_is_skipped(
    tmp_path,
):
    file_path = create_ingestion_file(
        tmp_path,
        document_type="resume",
    )

    classifier = FakeClassifier({
        "predicted_type": "transcript",
        "classification_status": "CLASSIFIED",
        "confidence": 0.90,
        "scores": {"transcript": 7},
        "evidence": [],
        "reason": "Test type conflict",
    })

    extractor = FakeExtractor()

    updates = run_document_extraction(
        create_state(file_path),
        classifier=classifier,
        extractor=extractor,
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "partial"
    assert "DOC001" in updates["extraction"]["skipped_document_ids"]

    assert extractor.calls == []
    assert updates["workflow"]["human_review_required"] is True


def test_extraction_failure_is_recorded(
    tmp_path,
    monkeypatch,
):
    file_path = create_ingestion_file(tmp_path)

    monkeypatch.setitem(
        agent_module.SCHEMA_BY_TYPE,
        "resume",
        DummyExtraction,
    )

    state = create_state(file_path)

    updates = run_document_extraction(
        state,
        classifier=FakeClassifier(),
        extractor=FakeExtractor(should_fail=True),
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "failed"
    assert "DOC001" in updates["extraction"]["failed_document_ids"]

    assert updates["candidate"]["documents"][0]["status"] == "failed"

    assert updates["workflow"]["human_review_required"] is True
    assert updates["errors"]


def test_invalid_extraction_data_is_not_saved(
    tmp_path,
    monkeypatch,
):
    file_path = create_ingestion_file(tmp_path)

    monkeypatch.setitem(
        agent_module.SCHEMA_BY_TYPE,
        "resume",
        DummyExtraction,
    )

    class InvalidExtractor:
        def process_document(self, candidate_id, document_type):
            return {
                "status": "SUCCESS",
                "data": {"unexpected_field": "invalid"},
            }

    updates = run_document_extraction(
        create_state(file_path),
        classifier=FakeClassifier(),
        extractor=InvalidExtractor(),
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "failed"
    assert "DOC001" in updates["extraction"]["failed_document_ids"]
    assert "DOC001" not in updates["extraction"]["document_extractions"]


def test_empty_document_list_requires_review():
    state = create_state()

    updates = run_document_extraction(state)

    assert updates["extraction"]["status"] == "failed"
    assert updates["workflow"]["human_review_required"] is True
    assert updates["workflow"]["human_review_status"] == "pending"