"""HireVerify AI - Phase 4.8.1 final initial retrieval quality evaluation.

Runs retrieval-only against the previously validated Phase 4.6 temporary ChromaDB.
It never creates, deletes, updates, or migrates ChromaDB records.

Run from project root in the HNSW-compatible environment:
    python phase_4_8_1_final_evaluation.py

Outputs:
    reports/phase_4_8/phase_4_8_1_final_report.json
    reports/phase_4_8/phase_4_8_1_retrieval_review.csv
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig
from backend.app.rag.semantic_retriever import SemanticRetriever

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "data" / "knowledge_base" / "chroma_index_summary.json"
OUT_DIR = ROOT / "reports" / "phase_4_8"
REPORT_PATH = OUT_DIR / "phase_4_8_1_final_report.json"
CSV_PATH = OUT_DIR / "phase_4_8_1_retrieval_review.csv"
TOP_K = 10

# Relevance judgments were reviewed against the supplied chunks.jsonl source
# corpus. "partial" is recorded for audit but excluded from strict binary
# relevance metrics. These are document-level, not chunk-level, judgments.
QUERIES = [
    {"query_id":"Q01", "query":"What qualifications and eligibility are prescribed for Labour Officer or Labour Welfare Officer posts?", "judgments":{"HV-REC-003":"relevant"}, "rationale":"The source is the model recruitment rules specifically for Labour Officer/Labour Welfare Officer posts."},
    {"query_id":"Q02", "query":"What are the recruitment rules and educational qualifications for Group A and Group B EDP cadre posts?", "judgments":{"HV-REC-001":"relevant"}, "rationale":"The source is the model recruitment rules for Group A and B EDP cadre posts."},
    {"query_id":"Q03", "query":"What rules govern recognition of open and distance learning and online degree programmes?", "judgments":{"HV-ACA-001":"relevant", "HV-ACA-002":"relevant", "HV-ACA-010":"partial"}, "rationale":"ACA-001 is the UGC ODL/Online Regulations 2020 and ACA-002 amends those regulations in 2024. ACA-010 is a broad UGC FAQ with recognition information but is not specifically the ODL/Online regulation source."},
    {"query_id":"Q04", "query":"What conditions govern awarding a VTU Bachelor of Engineering degree under the 2022 regulations?", "judgments":{"HV-INS-002":"relevant"}, "rationale":"The source is VTU's Award of Bachelor of Engineering/Technology Degree Regulations, 2022."},
    {"query_id":"Q05", "query":"What degree requirements and academic rules apply under VTU's 2018 OBE CBCS scheme?", "judgments":{"HV-INS-001":"relevant"}, "rationale":"The source is VTU's 2018 OBE and CBCS B.E./B.Tech regulations."},
    {"query_id":"Q06", "query":"What is the role of the National Academic Depository in verifying academic awards and certificates?", "judgments":{"HV-VER-006":"relevant", "HV-VER-007":"relevant", "HV-VER-008":"partial", "HV-VER-009":"partial"}, "rationale":"VER-006 describes NAD; VER-007 is the DigiLocker NAD verifier FAQ covering registration, consent and verification. VER-008 is general DigiLocker platform background; VER-009 concerns free certificate verification by institutions but is not specifically NAD."},
    {"query_id":"Q07", "query":"What requirements and guidelines apply to adopting the Choice Based Credit System in universities?", "judgments":{"HV-ACA-008":"relevant", "HV-INS-001":"relevant", "HV-INS-002":"relevant", "HV-INS-003":"relevant"}, "rationale":"ACA-008 is the UGC CBCS adoption guideline; INS-001 and INS-002 are VTU CBCS regulations (2018 and 2022); INS-003 is Anna University's CBCS regulation."},
    {"query_id":"Q08", "query":"What are the UGC specifications for degree titles and degree nomenclature?", "judgments":{"HV-ACA-006":"relevant", "HV-ACA-010":"relevant", "HV-ACA-005":"partial"}, "rationale":"ACA-006 is a UGC amendment to the specification of degrees; ACA-010 contains UGC FAQ entries on specified degree titles and validity. ACA-005 is a draft minimum-standards regulation, related to degree-awarding rules but not the primary degree-nomenclature source."},
    {"query_id":"Q09", "query":"What minimum CGPA is required under the sample hiring eligibility policy?", "judgments":{"HV-SYN-002":"relevant"}, "rationale":"SYN-002 is the synthetic minimum CGPA/percentage policy. SYN-001 is the broader hiring policy and does not itself set the numeric minimum."},
    {"query_id":"Q10", "query":"What eligibility criteria are described in the sample hiring policy?", "judgments":{"HV-SYN-001":"relevant", "HV-SYN-002":"relevant", "HV-SYN-003":"relevant", "HV-SYN-004":"relevant"}, "rationale":"The four synthetic policy documents collectively cover degree/institution eligibility, minimum academic score, experience and certification eligibility."},
]


def metrics(ids: list[str], judgments: dict[str, str], k: int) -> dict[str, Any]:
    top = ids[:k]
    relevant = {doc for doc, grade in judgments.items() if grade == "relevant"}
    hits = [doc for doc in top if doc in relevant]
    # Two transparent denominators: precision among documents actually returned,
    # and slot-normalized precision where missing unique-document slots count as misses.
    actual_precision = len(hits) / len(top) if top else 0.0
    slot_precision = len(hits) / k if k else 0.0
    recall = len(set(hits)) / len(relevant) if relevant else 0.0
    rr = next((1.0 / rank for rank, doc in enumerate(top, 1) if doc in relevant), 0.0)
    return {
        f"document_precision_returned_at_{k}": round(actual_precision, 4),
        f"document_precision_slot_normalized_at_{k}": round(slot_precision, 4),
        f"document_recall_at_{k}": round(recall, 4),
        f"document_mrr_at_{k}": round(rr, 4),
        f"unique_documents_returned_at_{k}": len(top),
        f"relevant_documents_available": len(relevant),
    }


def main() -> int:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Index summary not found: {SUMMARY_PATH}")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if summary.get("index_status") != "VALIDATED_TEST_DATABASE":
        raise RuntimeError("Index is not marked VALIDATED_TEST_DATABASE; refusing to run.")
    if summary.get("production_migration", {}).get("status") != "NOT_PERFORMED":
        raise RuntimeError("Production migration status changed; inspect target before proceeding.")

    db_path = Path(summary["database"]["persist_directory"])
    if not db_path.is_dir():
        raise FileNotFoundError(f"Validated temporary index not found: {db_path}. No database was created.")
    expected = int(summary["index_statistics"]["total_chunks"])
    config = EmbeddingConfig(
        model_name=summary["database"]["embedding_model"],
        expected_dimension=int(summary["database"]["embedding_dimension"]),
        knowledge_base_dir=ROOT / "data" / "knowledge_base",
    )
    store = ChromaVectorStore(config=config, persist_directory=db_path,
                              collection_name=summary["database"]["collection_name"])
    count = store.collection.count()
    if count != expected:
        raise RuntimeError(f"Index count mismatch: summary={expected}, actual={count}. Refusing to benchmark.")

    retriever = SemanticRetriever(config=config, store=store)
    results, latencies = [], []
    csv_rows = []
    agg_rows = {5: [], 10: []}
    for item in QUERIES:
        start = time.perf_counter()
        response = retriever.retrieve(item["query"], top_k=TOP_K)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        chunks = response.get("results", [])
        # Preserve every returned chunk, not just one chunk per document.
        all_chunks = []
        unique_docs = []
        seen = set()
        for rank, result in enumerate(chunks, 1):
            md = result.get("metadata") or {}
            doc_id = md.get("document_id")
            row = {
                "rank": rank,
                "chunk_id": result.get("chunk_id"),
                "document_id": doc_id,
                "title": md.get("title"),
                "page_number": md.get("page_number"),
                "similarity_score": result.get("similarity_score"),
                "text": result.get("text") or "",
            }
            all_chunks.append(row)
            csv_rows.append({"query_id":item["query_id"], "query":item["query"], **row,
                             "human_document_judgment":item["judgments"].get(doc_id, "unjudged"),
                             "judgment_rationale":item["rationale"]})
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                unique_docs.append({k: row[k] for k in ("rank","chunk_id","document_id","title","page_number","similarity_score")})
        ids = [d["document_id"] for d in unique_docs]
        metric_set = {}
        for k in (5, 10):
            m = metrics([row["document_id"] for row in all_chunks], item["judgments"], k)
            metric_set.update(m)
            agg_rows[k].append(m)
        results.append({
            "query_id":item["query_id"], "query":item["query"],
            "document_relevance_judgments":item["judgments"],
            "judgment_rationale":item["rationale"],
            "retriever_status":response.get("status"),
            "retrieved_chunk_count":len(chunks),
            "retrieved_chunks":all_chunks,
            "retrieved_unique_documents":unique_docs,
            "latency_ms":round(latency,3), "metrics":metric_set,
        })
        print(f"{item['query_id']} | {latency:.1f} ms | docs={ids} | P-returned@5={metric_set['document_precision_returned_at_5']:.3f} | R@5={metric_set['document_recall_at_5']:.3f} | MRR@5={metric_set['document_mrr_at_5']:.3f}")

    aggregate = {
        "mean_latency_ms":round(statistics.mean(latencies),3),
        "median_latency_ms":round(statistics.median(latencies),3),
        "metrics_at_5":{key:round(statistics.mean(x[key] for x in agg_rows[5]),4) for key in agg_rows[5][0]},
        "metrics_at_10":{key:round(statistics.mean(x[key] for x in agg_rows[10]),4) for key in agg_rows[10][0]},
    }
    report = {
        "phase_task":"4.8.1 Evaluate initial retrieval quality",
        "evaluation_status":"BENCHMARK_EXECUTED_SUCCESSFULLY; METRIC_WINDOW_CORRECTED",
        "database_path":str(db_path), "collection_name":store.collection.name,
        "index_status":summary["index_status"], "indexed_chunks":count,
        "embedding_model":config.model_name, "embedding_dimension":config.expected_dimension,
        "retrieval_configuration":{"retriever":"SemanticRetriever", "top_k":TOP_K,
          "similarity_threshold":None,"metadata_filter":None,"distance_metric":"cosine"},
        "evaluation_method":{
          "relevance_unit":"document", "judgments":"reviewed against supplied source corpus; relevant/partial/unjudged",
          "partial_relevance_in_binary_metrics":False,
          "precision_returned":"strictly relevant unique documents among the first K retrieved chunks divided by the number of unique documents represented in those K chunks",
          "precision_slot_normalized":"strictly relevant unique documents represented in the first K retrieved chunks divided by K; this is a slot-normalized measure, not conventional precision when chunks repeat documents",
          "recall":"strictly relevant unique documents represented in the first K retrieved chunks divided by all strictly relevant documents judged for the query",
          "mrr":"reciprocal rank of the first strictly relevant unique document within the first K retrieved chunks; rank is among unique documents ordered by first chunk occurrence in that window",
          "chunk_evidence":"all returned chunks are retained with rank, chunk ID, document ID, similarity and text; metrics are computed separately over the first K chunk window before document deduplication",
        },
        "query_count":len(results), "aggregate":aggregate, "queries":results,
        "limitations":[
          "Document-level judgments do not establish relevance of every chunk in a document.",
          "Judgments are based on the supplied extracted source corpus; domain-owner review remains advisable for production evaluation.",
          "Latency is a local single-run measurement and is sensitive to model warm-up, hardware and cache state.",
          "This is retrieval-only and does not modify the ChromaDB collection.",
        ],
        "database_write_operations":"NONE",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        fields=["query_id","query","rank","chunk_id","document_id","title","page_number","similarity_score","human_document_judgment","judgment_rationale","text"]
        writer=csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(csv_rows)
    print("\nAGGREGATE")
    print(json.dumps(aggregate, indent=2))
    print(f"\nReport: {REPORT_PATH}\nChunk review CSV: {CSV_PATH}")
    print("ChromaDB writes: NONE")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nEVALUATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
