
# HireVerify AI — Phase 6.1 Database Design

## Requirements

- Store recruiter-facing application data independently of LangGraph checkpoint state.
- Persist candidates, job descriptions, document metadata, structured extraction outputs, verification reports, discrepancy findings and human-review decisions.
- Retain JSON payloads for evolving structured outputs while keeping queryable identifiers, statuses, timestamps and relationships in relational columns.
- Use SQLite, parameterized statements, foreign-key enforcement and indexes on frequently filtered relationship/status fields.
- Support CRUD operations through a Python repository facade (`HireVerifyDatabase`).
- Store document paths/metadata, not document bytes in SQLite.
- Use an application database (`data/hireverify_app.sqlite`) distinct from `data/hireverify_workflows.sqlite` (LangGraph checkpoints/registry).
- Support overriding the app database path with `HIREVERIFY_APP_DB`.
- Preserve human review as human-authored records; no automated rejection decision is stored or implied.

## Entities

1. **candidates** — candidate identity/contact and application status.
2. **job_descriptions** — job metadata, source text/path and optional structured requirements.
3. **documents** — candidate document metadata and file reference, ingestion status and checksum.
4. **extraction_results** — extraction payloads, evidence, model and errors for a document.
5. **verification_results** — consolidated candidate/job analysis payload, linked workflow run and status.
6. **discrepancies** — findings associated with a verification and candidate, severity, status and source references.
7. **reviews** — reviewer decisions/comments and optional request for additional documents, linked to candidate, verification and/or finding.

## Relationship summary

- Candidate 1—N Documents; candidate 1—N Extraction Results; candidate 1—N Verification Results; candidate 1—N Discrepancies; candidate 1—N Reviews.
- Job 1—N Documents (optional association); job 1—N Verification Results.
- Document 1—N Extraction Results.
- Verification 1—N Discrepancies; verification 1—N Reviews.
- Discrepancy 1—N Reviews.
- Deleting a candidate cascades to their application records.
- Deleting a job sets optional job references to NULL.
- Deleting a document cascades its extraction results.
- Deleting a verification cascades discrepancies; review references to deleted verification/finding are set NULL.

## Entity relationship diagram

\`\`\`mermaid
erDiagram
    CANDIDATES ||--o{ DOCUMENTS : owns
    CANDIDATES ||--o{ EXTRACTION_RESULTS : has
    DOCUMENTS ||--o{ EXTRACTION_RESULTS : source
    CANDIDATES ||--o{ VERIFICATION_RESULTS : analyzed
    JOB_DESCRIPTIONS ||--o{ VERIFICATION_RESULTS : targets
    JOB_DESCRIPTIONS o|--o{ DOCUMENTS : associated
    VERIFICATION_RESULTS ||--o{ DISCREPANCIES : identifies
    CANDIDATES ||--o{ DISCREPANCIES : concerns
    CANDIDATES ||--o{ REVIEWS : receives
    VERIFICATION_RESULTS o|--o{ REVIEWS : reviewed
    DISCREPANCIES o|--o{ REVIEWS : reviewed
\`\`\`

## Repository API

The `HireVerifyDatabase` class exposes create/get/list/update/delete operations where applicable, with filtered listing for candidate, job, document, extraction, verification, discrepancy and review records.

JSON payloads are stored as text and returned as stored; callers decode JSON fields when they need structured values.

## File layout

- `backend/app/database/database.py`: schema, connection configuration and repository operations.
- `backend/app/database/__init__.py`: public package exports.
- `backend/tests/test_application_database.py`: isolated database tests using temporary database files.
- `data/hireverify_app.sqlite`: runtime default database location (created on initialization; not committed as source).

## Non-goals for Phase 6.1

Authentication/authorization, API endpoints, upload handling, production migration management, ORM adoption, PDF report delivery, frontend integration and workflow-trigger integration are deferred to later Phase 6 sub-phases.