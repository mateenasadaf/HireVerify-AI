"""End-to-end API regression tests for explicit document types.

Bug: a resume uploaded with ``document_type=resume`` was ingested
correctly, but the rule-based classifier found no phrases in it
(scores 0/0/0 -> UNKNOWN/UNCERTAIN). The extraction agent then skipped
the document and forced human review, and approving the review jumped
straight to report generation with nothing extracted.

These tests drive the real FastAPI routes, PDF ingestion, ingestion
JSON persistence, classifier, extraction node, human-review node and
resume endpoint. Only the LLM-backed extractor/evidence generator and
the downstream analysis nodes are stubbed.
"""

import io
import uuid
from types import SimpleNamespace

import fitz
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

import backend.app.agents.document_extraction_agent as agent_module
import backend.app.agents.workflow_graph as workflow_graph
import backend.app.agents.workflow_runner as workflow_runner
from backend.app.api import document_routes, workflow_routes
from backend.app.database.database import HireVerifyDatabase
from backend.app.main import app


# ---------------------------------------------------------
# Sample PDF content
# ---------------------------------------------------------

# No phrase known to the classifier: reproduces the reported
# 0/0/0 -> UNKNOWN result even with the extended vocabulary.
RESUME_NO_KNOWN_PHRASES = [
    "PRIYA SHARMA",
    "priya.sharma@example.com  +91 90000 00000",
    "I design and build backend systems in Python.",
    "B.Tech in Computer Science, 2022.",
    "Worked at Acme Corp on payment APIs.",
]

# Uses ordinary section headings found in real resumes.
RESUME_REAL_HEADINGS = [
    "PRIYA SHARMA",
    "linkedin.com/in/priya | github.com/priya",
    "SKILLS",
    "Python, FastAPI, SQL",
    "EXPERIENCE",
    "Software Engineer, Acme Corp",
    "PROJECTS",
    "Resume parser",
]

# Clearly a transcript, but uploaded as a "resume".
TRANSCRIPT_TEXT = [
    "Academic Transcript",
    "Student Information",
    "Semester Results",
    "Final CGPA 8.4",
]


def make_pdf(lines):
    pdf = fitz.open()
    page = pdf.new_page()

    y = 72

    for line in lines:
        page.insert_text((72, y), line)
        y += 18

    output = io.BytesIO()
    pdf.save(output)
    pdf.close()

    return output.getvalue()


# ---------------------------------------------------------
# Stubs
# ---------------------------------------------------------

class DummyExtraction(BaseModel):
    name: str


class StubExtractor:
    calls = []

    def process_document(self, candidate_id, document_type):
        StubExtractor.calls.append((candidate_id, document_type))

        return {
            "status": "SUCCESS",
            "input_file": f"{candidate_id}_{document_type}.json",
            "output_file": "stub_output.json",
            "data": {"name": "Priya Sharma"},
        }


class StubEvidenceSummary(BaseModel):
    total_fields: int = 1


class StubEvidenceReport(BaseModel):
    # A Pydantic model, like the real report: the workflow state is
    # checkpointed, so it must be serialisable.
    candidate_id: str
    document_type: str
    records: list = []
    summary: StubEvidenceSummary = StubEvidenceSummary()


class StubEvidenceGenerator:
    def generate(self, candidate_id, document_type, overwrite=False):
        return StubEvidenceReport(
            candidate_id=candidate_id,
            document_type=document_type,
        )


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    db = HireVerifyDatabase(tmp_path / "application.sqlite")

    candidate = db.create_candidate(
        full_name="Priya Sharma",
        email="priya@example.com",
    )

    job = db.create_job(
        title="Backend Engineer",
        company="Test Company",
    )

    ingestion_dir = tmp_path / "ingestion"

    # Upload API
    monkeypatch.setattr(document_routes, "get_database", lambda: db)
    monkeypatch.setattr(document_routes, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(document_routes, "INGESTION_DIR", ingestion_dir)

    # Workflow API
    monkeypatch.setattr(workflow_routes, "get_default_database", lambda: db)

    # Extraction agent: real classifier / ingestion JSON loading,
    # stubbed LLM-backed pieces.
    StubExtractor.calls = []

    monkeypatch.setattr(agent_module, "INGESTION_DIR", ingestion_dir)
    monkeypatch.setattr(agent_module, "StructuredDocumentExtractor", StubExtractor)
    monkeypatch.setattr(agent_module, "EvidenceGenerator", StubEvidenceGenerator)

    for document_type in ("resume", "transcript", "certificate"):
        monkeypatch.setitem(
            agent_module.SCHEMA_BY_TYPE,
            document_type,
            DummyExtraction,
        )

    # Downstream analysis nodes are stubbed; routing, extraction,
    # human review, finalizer and checkpointing are real.
    executed = []

    def stub_node(name, update):
        def node(state):
            executed.append(name)
            return update
        return node

    monkeypatch.setattr(
        workflow_graph,
        "qualification_node",
        stub_node("qualification", {
            "qualification": {"status": "completed", "warnings": []}
        }),
    )
    monkeypatch.setattr(
        workflow_graph,
        "verification_node",
        stub_node("verification", {
            "verification": {"status": "completed", "warnings": []}
        }),
    )
    monkeypatch.setattr(
        workflow_graph,
        "report_node",
        stub_node("report", {
            "report": {"status": "completed"}
        }),
    )

    monkeypatch.setattr(
        workflow_runner,
        "hireverify_graph",
        workflow_graph.build_hireverify_graph(),
    )

    client = TestClient(app, raise_server_exceptions=False)

    return SimpleNamespace(
        client=client,
        db=db,
        candidate_id=candidate["candidate_id"],
        job_id=job["job_id"],
        ingestion_dir=ingestion_dir,
        executed=executed,
    )


def upload(env, lines, document_type=None):
    data = {"document_type": document_type} if document_type else {}

    response = env.client.post(
        f"/api/v1/candidates/{env.candidate_id}/documents",
        files={
            "file": (
                "resume.pdf",
                make_pdf(lines),
                "application/pdf",
            )
        },
        data=data,
    )

    assert response.status_code == 200, response.text

    return response.json()["data"]


def start(env):
    response = env.client.post(
        "/api/v1/workflows/start",
        headers={"Idempotency-Key": f"key-{uuid.uuid4().hex}"},
        json={
            "candidate_id": env.candidate_id,
            "job_id": env.job_id,
        },
    )

    assert response.status_code == 202, response.text

    return response.json()["data"]


def workflow_state(env, run_id):
    response = env.client.get(f"/api/v1/workflows/{run_id}")

    assert response.status_code == 200, response.text

    return response.json()["data"]


def event_types(state):
    return [
        event["event_type"]
        for event in state["state"].get("events", [])
    ]


# ---------------------------------------------------------
# Upload: explicit type is honoured even if classifier is unsure
# ---------------------------------------------------------

def test_upload_with_explicit_type_persists_json_even_when_classifier_is_unknown(
    env,
):
    data = upload(env, RESUME_NO_KNOWN_PHRASES, document_type="resume")

    assert data["classification"]["predicted_type"] == "UNKNOWN"
    assert data["document"]["document_type"] == "resume"

    expected = (
        env.ingestion_dir
        / "resume"
        / f"{env.candidate_id}_resume.json"
    )

    assert expected.is_file()


def test_upload_without_type_classifies_real_world_resume(env):
    data = upload(env, RESUME_REAL_HEADINGS)

    assert data["classification"]["predicted_type"] == "resume"
    assert data["document"]["document_type"] == "resume"

    assert (
        env.ingestion_dir
        / "resume"
        / f"{env.candidate_id}_resume.json"
    ).is_file()


# ---------------------------------------------------------
# Workflow: declared resume with no classifier evidence
# ---------------------------------------------------------

def test_declared_resume_with_unknown_classification_is_extracted(env):
    upload(env, RESUME_NO_KNOWN_PHRASES, document_type="resume")

    run = start(env)

    assert run["interrupted"] is False
    assert run["status"] == "completed"

    state = workflow_state(env, run["run_id"])
    extraction = state["state"]["extraction"]

    assert extraction["status"] == "completed"
    assert extraction["skipped_document_ids"] == []
    assert extraction["warnings"] == []
    assert len(extraction["document_extractions"]) == 1

    assert StubExtractor.calls == [(env.candidate_id, "resume")]

    # Analysis proceeds past extraction without a human-review stop.
    assert env.executed == ["qualification", "verification", "report"]

    assert "classification_unconfirmed" in event_types(state)
    assert state["state"]["workflow"]["human_review_required"] is False


# ---------------------------------------------------------
# Workflow: genuine conflict still requires human review,
# and the resume endpoint behaves as implemented.
# ---------------------------------------------------------

def test_conflicting_document_still_interrupts_for_human_review(env):
    upload(env, TRANSCRIPT_TEXT, document_type="resume")

    run = start(env)

    assert run["interrupted"] is True
    assert run["status"] == "interrupted"

    state = workflow_state(env, run["run_id"])

    assert state["next"] == ["human_review"]

    extraction = state["state"]["extraction"]

    assert extraction["status"] == "partial"
    assert len(extraction["skipped_document_ids"]) == 1
    assert StubExtractor.calls == []
    assert "document_type_conflict" in event_types(state)

    workflow = state["state"]["workflow"]

    assert workflow["human_review_status"] == "pending"
    assert workflow["status"] == "awaiting_human_review"

    # The interruption is attributed to the extraction node, not
    # the stale "workflow_entry" value.
    assert workflow["current_node"] == "document_extraction_agent"


def test_resume_rejects_value_that_is_not_a_review_decision(env):
    upload(env, TRANSCRIPT_TEXT, document_type="resume")

    run = start(env)

    response = env.client.post(
        f"/api/v1/workflows/{run['run_id']}/resume",
        json={"resume_value": "approved"},
    )

    assert response.status_code == 409
    assert "dictionary" in response.text

    # The run is still waiting for a valid decision.
    assert workflow_state(env, run["run_id"])["interrupted"] is True


def test_resume_with_valid_decision_is_persisted_and_continues(env):
    upload(env, TRANSCRIPT_TEXT, document_type="resume")

    run = start(env)

    response = env.client.post(
        f"/api/v1/workflows/{run['run_id']}/resume",
        json={
            "resume_value": {
                "decision": "approve",
                "reviewer_id": "reviewer_001",
                "comments": "Document reviewed manually.",
            }
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["data"]["interrupted"] is False

    state = workflow_state(env, run["run_id"])
    review = state["state"]["human_review"]

    assert review["review_status"] == "approved"
    assert review["decisions"][0]["reviewer_id"] == "reviewer_001"

    # Existing routing: an approval moves on to report generation.
    assert env.executed == ["report"]
    assert state["state"]["workflow"]["human_review_status"] == "completed"
