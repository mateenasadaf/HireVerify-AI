
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import backend.app.agents.document_extraction_agent as agent_module

from backend.app.agents.state_updates import create_initial_state
from backend.app.agents.document_extraction_agent import (
    run_document_extraction,
)


# ---------------------------------------------------------
# Dummy schema used by tests
# ---------------------------------------------------------

class DummyExtraction(BaseModel):
    name: str


# ---------------------------------------------------------
# Fake document classifier
# ---------------------------------------------------------

class FakeClassifier:
    def __init__(self, result=None):
        self.result = result

    def classify(self, text):
        # Return explicitly configured classification.
        if self.result is not None:
            return self.result

        normalized_text = text.strip().lower()

        if normalized_text in {
            "resume",
            "transcript",
            "certificate",
        }:
            document_type = normalized_text
        else:
            document_type = "resume"

        return {
            "predicted_type": document_type,
            "classification_status": "CLASSIFIED",
            "confidence": 0.99,
            "scores": {document_type: 8},
            "matched_phrases": [],
            "evidence": [],
            "reason": "Test classification",
        }


# ---------------------------------------------------------
# Fake structured extractor
# ---------------------------------------------------------

class FakeExtractor:
    def __init__(self, should_fail=False, data=None):
        self.should_fail = should_fail
        self.data = data or {"name": "Test Candidate"}
        self.calls = []

    def process_document(self, candidate_id, document_type):
        self.calls.append((candidate_id, document_type))

        if self.should_fail:
            raise RuntimeError("Simulated extraction failure")

        return {
            "status": "SUCCESS",
            "input_file": f"{candidate_id}_{document_type}.json",
            "output_file": "test_output.json",
            "data": self.data,
        }


# ---------------------------------------------------------
# Fake evidence generator
# ---------------------------------------------------------

class FakeEvidenceGenerator:
    def __init__(self, should_fail=False, records=None):
        self.should_fail = should_fail
        self.records = records or []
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
            records=self.records,
            summary=SimpleNamespace(total_fields=1),
        )


# ---------------------------------------------------------
# Test helper functions
# ---------------------------------------------------------

def create_ingestion_file(
    tmp_path: Path,
    document_type="resume",
    candidate_id="CAND0001",
):
    folder = tmp_path / document_type
    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / f"{candidate_id}_{document_type}.json"

    file_path.write_text(
        (
            '{"pages": ['
            '{"page_number": 1, "text": "Test document"}'
            ']}'
        ),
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


# ---------------------------------------------------------
# Schema fixture
# ---------------------------------------------------------

@pytest.fixture
def patched_schema(monkeypatch):
    # Use the same lightweight schema for all supported
    # document types involved in these tests.
    monkeypatch.setitem(
        agent_module.SCHEMA_BY_TYPE,
        "resume",
        DummyExtraction,
    )

    monkeypatch.setitem(
        agent_module.SCHEMA_BY_TYPE,
        "transcript",
        DummyExtraction,
    )

    monkeypatch.setitem(
        agent_module.SCHEMA_BY_TYPE,
        "certificate",
        DummyExtraction,
    )


# ---------------------------------------------------------
# TEST 1: Successful extraction
# ---------------------------------------------------------

def test_successful_extraction_updates_graph_state(
    tmp_path,
    patched_schema,
):
    file_path = create_ingestion_file(tmp_path)

    extractor = FakeExtractor()
    evidence_generator = FakeEvidenceGenerator()

    updates = run_document_extraction(
        create_state(file_path),
        classifier=FakeClassifier(),
        extractor=extractor,
        evidence_generator=evidence_generator,
        ingestion_dir=tmp_path,
        text_loader=lambda path: path.parent.name,
    )

    extraction = updates["extraction"]

    assert extraction["status"] == "completed"

    assert "DOC001" in extraction["document_extractions"]
    assert "DOC001" in extraction["evidence_reports"]

    extracted = extraction["document_extractions"]["DOC001"]

    assert isinstance(extracted, DummyExtraction)
    assert extracted.name == "Test Candidate"

    assert updates["candidate"]["documents"][0]["status"] == "extracted"

    assert extractor.calls == [
        ("CAND0001", "resume")
    ]

    assert evidence_generator.calls == [
        ("CAND0001", "resume", True)
    ]

    assert any(
        event["event_type"] == "document_extracted"
        for event in updates["events"]
    )

    assert any(
        event["event_type"] == "completed"
        for event in updates["events"]
    )


# ---------------------------------------------------------
# TEST 2: Uncertain classification
# ---------------------------------------------------------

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
        "reason": "Insufficient classification evidence.",
    })

    extractor = FakeExtractor()

    updates = run_document_extraction(
        create_state(file_path),
        classifier=classifier,
        extractor=extractor,
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Unclear document",
    )

    assert updates["extraction"]["status"] == "partial"

    assert (
        "DOC001"
        in updates["extraction"]["skipped_document_ids"]
    )

    assert extractor.calls == []

    assert updates["workflow"]["human_review_required"] is True

    assert (
        updates["workflow"]["human_review_status"] == "pending"
    )

    assert any(
        event["event_type"] == "classification_uncertain"
        for event in updates["events"]
    )


# ---------------------------------------------------------
# TEST 3: Declared and classified document type conflict
# ---------------------------------------------------------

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

    assert (
        "DOC001"
        in updates["extraction"]["skipped_document_ids"]
    )

    assert extractor.calls == []

    assert updates["workflow"]["human_review_required"] is True

    assert any(
        event["event_type"] == "document_type_conflict"
        for event in updates["events"]
    )


# ---------------------------------------------------------
# TEST 4: Extraction failure
# ---------------------------------------------------------

def test_extraction_failure_is_recorded(
    tmp_path,
    patched_schema,
):
    file_path = create_ingestion_file(tmp_path)

    updates = run_document_extraction(
        create_state(file_path),
        classifier=FakeClassifier(),
        extractor=FakeExtractor(should_fail=True),
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "failed"

    assert (
        "DOC001"
        in updates["extraction"]["failed_document_ids"]
    )

    assert updates["candidate"]["documents"][0]["status"] == "failed"

    assert updates["workflow"]["human_review_required"] is True

    assert updates["errors"]

    assert any(
        event["event_type"] == "document_failed"
        for event in updates["events"]
    )


# ---------------------------------------------------------
# TEST 5: Invalid extraction data
# ---------------------------------------------------------

def test_invalid_extraction_data_is_not_saved(
    tmp_path,
    patched_schema,
):
    file_path = create_ingestion_file(tmp_path)

    invalid_extractor = FakeExtractor(
        data={"unexpected_field": "invalid"}
    )

    updates = run_document_extraction(
        create_state(file_path),
        classifier=FakeClassifier(),
        extractor=invalid_extractor,
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "failed"

    assert (
        "DOC001"
        in updates["extraction"]["failed_document_ids"]
    )

    assert (
        "DOC001"
        not in updates["extraction"]["document_extractions"]
    )


# ---------------------------------------------------------
# TEST 6: Evidence generation failure
# ---------------------------------------------------------

def test_evidence_generation_failure_is_recorded(
    tmp_path,
    patched_schema,
):
    file_path = create_ingestion_file(tmp_path)

    updates = run_document_extraction(
        create_state(file_path),
        classifier=FakeClassifier(),
        extractor=FakeExtractor(),
        evidence_generator=FakeEvidenceGenerator(
            should_fail=True
        ),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "failed"

    assert (
        "DOC001"
        in updates["extraction"]["failed_document_ids"]
    )

    # Do not save an extraction as successful when evidence
    # generation fails.
    assert (
        "DOC001"
        not in updates["extraction"]["document_extractions"]
    )

    assert updates["workflow"]["human_review_required"] is True


# ---------------------------------------------------------
# TEST 7: Ambiguous evidence requires human review
# ---------------------------------------------------------

def test_ambiguous_evidence_requests_human_review(
    tmp_path,
    patched_schema,
):
    file_path = create_ingestion_file(tmp_path)

    ambiguous_record = SimpleNamespace(
        status="AMBIGUOUS",
        value="Test Candidate",
    )

    updates = run_document_extraction(
        create_state(file_path),
        classifier=FakeClassifier(),
        extractor=FakeExtractor(),
        evidence_generator=FakeEvidenceGenerator(
            records=[ambiguous_record]
        ),
        ingestion_dir=tmp_path,
        text_loader=lambda path: "Test document",
    )

    assert updates["extraction"]["status"] == "completed"

    assert updates["workflow"]["human_review_required"] is True

    assert (
        "DOC001"
        in updates["extraction"]["document_extractions"]
    )


# ---------------------------------------------------------
# TEST 8: All document events are preserved
# ---------------------------------------------------------

def test_all_document_events_are_preserved(
    tmp_path,
    patched_schema,
):
    create_ingestion_file(
        tmp_path,
        document_type="resume",
    )

    transcript_folder = tmp_path / "transcript"
    transcript_folder.mkdir(parents=True)

    transcript_file = transcript_folder / (
        "CAND0001_transcript.json"
    )

    transcript_file.write_text(
        (
            '{"pages": ['
            '{"page_number": 1, "text": "Transcript"}'
            ']}'
        ),
        encoding="utf-8",
    )

    documents = [
        {
            "document_id": "DOC001",
            "document_type": "resume",
            "status": "ingested",
        },
        {
            "document_id": "DOC002",
            "document_type": "transcript",
            "status": "ingested",
        },
    ]

    state = create_initial_state(
        candidate_id="CAND0001",
        job_id="JOB001",
        documents=documents,
    )

    classifier = FakeClassifier()

    updates = run_document_extraction(
        state,
        classifier=classifier,
        extractor=FakeExtractor(),
        evidence_generator=FakeEvidenceGenerator(),
        ingestion_dir=tmp_path,
        text_loader=lambda path: path.parent.name,
    )

    event_types = [
        event["event_type"]
        for event in updates["events"]
    ]

    assert event_types.count("started") == 1
    assert event_types.count("document_extracted") == 2
    assert event_types.count("completed") == 1

    assert len(updates["events"]) >= 4


# ---------------------------------------------------------
# TEST 9: Empty document list
# ---------------------------------------------------------

def test_empty_document_list_requires_review():
    state = create_initial_state(
        candidate_id="CAND0001",
        job_id="JOB001",
        documents=[],
    )

    updates = run_document_extraction(state)

    assert updates["extraction"]["status"] == "failed"

    assert updates["workflow"]["human_review_required"] is True

    assert (
        updates["workflow"]["human_review_status"] == "pending"
    )

    assert updates["errors"]



# ---------------------------------------------------------
# Regression: explicit document_type vs. UNCERTAIN classification
#
# Previously any UNCERTAIN classification skipped the document and
# forced human review, even when the uploader had declared the type
# and the classifier had found no evidence of any other type.
# ---------------------------------------------------------

NO_EVIDENCE = {
    "predicted_type": "UNKNOWN",
    "classification_status": "UNCERTAIN",
    "confidence": 0.0,
    "scores": {"resume": 0, "transcript": 0, "certificate": 0},
    "evidence": [],
    "reason": "Insufficient or ambiguous classification evidence.",
}


def _run_uncertain(
    tmp_path,
    classification,
    text="Some resume text",
    document_type="resume",
):
    file_path = create_ingestion_file(
        tmp_path,
        document_type=document_type,
    )

    extractor = FakeExtractor()
    evidence_generator = FakeEvidenceGenerator()

    updates = run_document_extraction(
        create_state(file_path, document_type=document_type),
        classifier=FakeClassifier(classification),
        extractor=extractor,
        evidence_generator=evidence_generator,
        ingestion_dir=tmp_path,
        text_loader=lambda path: text,
    )

    return updates, extractor, evidence_generator


def test_uncertain_with_no_contrary_evidence_uses_declared_type(
    tmp_path,
    patched_schema,
):
    updates, extractor, evidence_generator = _run_uncertain(
        tmp_path,
        NO_EVIDENCE,
    )

    extraction = updates["extraction"]

    assert extraction["status"] == "completed"
    assert "DOC001" in extraction["document_extractions"]
    assert extraction["skipped_document_ids"] == []
    assert extraction["warnings"] == []

    assert extractor.calls == [("CAND0001", "resume")]
    assert evidence_generator.calls == [("CAND0001", "resume", True)]

    # Human review must not be triggered by classification alone.
    assert "workflow" in updates
    assert updates["workflow"].get("human_review_required") is not True

    event_types = [e["event_type"] for e in updates["events"]]

    assert "classification_unconfirmed" in event_types
    assert "classification_uncertain" not in event_types

    extracted_event = next(
        e for e in updates["events"]
        if e["event_type"] == "document_extracted"
    )

    assert (
        extracted_event["details"]["classification_basis"]
        == "declared_type"
    )


def test_confirmed_classification_is_recorded_as_classifier_basis(
    tmp_path,
    patched_schema,
):
    updates, _, _ = _run_uncertain(
        tmp_path,
        {
            "predicted_type": "resume",
            "classification_status": "CLASSIFIED",
            "confidence": 0.9,
            "scores": {"resume": 8, "transcript": 0, "certificate": 0},
            "evidence": [],
            "reason": "ok",
        },
    )

    extracted_event = next(
        e for e in updates["events"]
        if e["event_type"] == "document_extracted"
    )

    assert (
        extracted_event["details"]["classification_basis"]
        == "classifier"
    )


def test_uncertain_with_rival_type_evidence_still_requires_review(
    tmp_path,
    patched_schema,
):
    # Declared resume, but transcript evidence reached the
    # classifier's minimum score: the safeguard must still apply.
    classification = {
        **NO_EVIDENCE,
        "scores": {"resume": 3, "transcript": 3, "certificate": 0},
    }

    updates, extractor, _ = _run_uncertain(tmp_path, classification)

    assert extractor.calls == []
    assert updates["extraction"]["status"] == "partial"
    assert "DOC001" in updates["extraction"]["skipped_document_ids"]
    assert updates["workflow"]["human_review_required"] is True

    assert any(
        e["event_type"] == "classification_uncertain"
        for e in updates["events"]
    )


def test_uncertain_with_empty_text_still_requires_review(tmp_path):
    updates, extractor, _ = _run_uncertain(
        tmp_path,
        {**NO_EVIDENCE, "reason": "No extractable text available."},
        text="   ",
    )

    assert extractor.calls == []
    assert updates["extraction"]["status"] == "partial"
    assert updates["workflow"]["human_review_required"] is True


def test_classifier_error_status_is_never_overridden(tmp_path):
    updates, extractor, _ = _run_uncertain(
        tmp_path,
        {**NO_EVIDENCE, "classification_status": "ERROR"},
    )

    assert extractor.calls == []
    assert updates["workflow"]["human_review_required"] is True


def test_review_update_preserves_current_node(tmp_path):
    # A review request must not overwrite this node's workflow
    # metadata with the stale copy from the incoming state
    # (previously current_node reverted to "workflow_entry").
    updates, _, _ = _run_uncertain(
        tmp_path,
        {**NO_EVIDENCE, "scores": {}},
    )

    assert updates["workflow"]["human_review_required"] is True
    assert (
        updates["workflow"]["current_node"]
        == "document_extraction_agent"
    )

    review_event = next(
        e for e in updates["events"]
        if e["event_type"] == "human_review_required"
    )

    assert review_event["node"] == "document_extraction_agent"
