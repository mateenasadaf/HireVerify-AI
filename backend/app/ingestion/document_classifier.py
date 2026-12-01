
"""
HireVerify AI - Document Type Classifier

Phase 2.3:
- Classifies resume, transcript and certificate documents.
- Uses extracted PDF text, not filenames or folder names.
- Produces evidence-backed classification results.
- Supports UNKNOWN when evidence is insufficient.
- Evaluates predictions against the dataset's folder labels.
"""

import csv
import json
from pathlib import Path
from collections import defaultdict


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_DIR = (
    PROJECT_ROOT / "data" / "processed" / "ingestion"
)

REPORT_DIR = PROJECT_ROOT / "reports"

DOCUMENT_TYPES = [
    "resume",
    "transcript",
    "certificate",
]

UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------
# CLASSIFICATION RULES
# ---------------------------------------------------------

# Each phrase has a weight.
# More distinctive phrases receive higher weights.

CLASSIFICATION_RULES = {

    "resume": {
        "candidate resume": 5,
        "technical skills": 3,
        "academic projects": 3,
        "application details": 2,
        "personal information": 1,
        "professional summary": 2,
        "work experience": 2,
        "career objective": 2,
        "employment history": 2,
        "professional experience": 2,

        # Generic section headings and contact links found in
        # real-world resumes that do not use the dataset template's
        # exact headings. Weights are deliberately low (1) so that
        # a single incidental word cannot classify a document; at
        # least MINIMUM_SCORE points of resume evidence are needed.
        "skills": 1,
        "experience": 1,
        "projects": 1,
        "certifications": 1,
        "linkedin": 1,
        "github": 1,
    },

    "transcript": {
        "academic transcript": 5,
        "semester results": 4,
        "final cgpa": 3,
        "student information": 2,
        "academic information": 2,
        "semester": 1,
        "credits earned": 2,
        "grade point average": 2,
    },

    "certificate": {
        "degree certificate": 5,
        "certificate id": 4,
        "degree awarded": 4,
        "year of graduation": 2,
        "certificate of completion": 3,
        "has successfully completed": 2,
        "certifies that": 2,
        "award of degree": 2,
        "graduation certificate": 4,
    },
}


# Classification safeguards.
MINIMUM_SCORE = 3
MINIMUM_SCORE_MARGIN = 1.5


# ---------------------------------------------------------
# DOCUMENT CLASSIFIER
# ---------------------------------------------------------

class DocumentClassifier:
    """
    Rule-based document classifier.

    Input:
        Extracted PDF text.

    Output:
        Predicted document type, confidence heuristic,
        scores and supporting textual evidence.
    """

    def __init__(self):

        self.rules = CLASSIFICATION_RULES

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize text for phrase matching."""

        return " ".join(
            text.lower().split()
        )

    def calculate_scores(self, text: str) -> dict:

        normalized_text = self.normalize_text(text)

        scores = {
            document_type: 0
            for document_type in self.rules
        }

        evidence = {
            document_type: []
            for document_type in self.rules
        }

        for document_type, phrases in self.rules.items():

            for phrase, weight in phrases.items():

                if phrase in normalized_text:

                    scores[document_type] += weight

                    evidence[document_type].append({
                        "phrase": phrase,
                        "weight": weight,
                    })

        return scores, evidence

    def classify(self, text: str) -> dict:

        if not text or not text.strip():

            return {
                "predicted_type": UNKNOWN,
                "classification_status": "UNCERTAIN",
                "confidence": 0.0,
                "scores": {
                    document_type: 0
                    for document_type in self.rules
                },
                "evidence": [],
                "reason": "No extractable text available.",
            }

        scores, evidence = self.calculate_scores(text)

        ranked_scores = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        best_type, best_score = ranked_scores[0]
        second_score = ranked_scores[1][1]

        margin = best_score - second_score

        # Require enough evidence and a clear separation
        # between the top two document type scores.
        if (
            best_score < MINIMUM_SCORE
            or margin < MINIMUM_SCORE_MARGIN
        ):

            return {
                "predicted_type": UNKNOWN,
                "classification_status": "UNCERTAIN",
                "confidence": 0.0,
                "scores": scores,
                "evidence": [],
                "reason": (
                    "Insufficient or ambiguous classification evidence."
                ),
            }

        # This is a rule-based confidence heuristic,
        # not a statistically calibrated probability.
        confidence = min(
            0.99,
            0.50 + 0.49 * (margin / max(best_score, 1)),
        )

        return {
            "predicted_type": best_type,
            "classification_status": "CLASSIFIED",
            "confidence": round(confidence, 4),
            "scores": scores,
            "evidence": evidence[best_type],
            "reason": (
                f"Classified as {best_type} using "
                f"{len(evidence[best_type])} matching phrase(s)."
            ),
        }


# ---------------------------------------------------------
# LOAD EXTRACTED DOCUMENT JSON
# ---------------------------------------------------------

def load_extracted_text(json_path: Path) -> str:

    with open(
        json_path,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    pages = data.get("pages", [])

    page_texts = [
        page.get("text", "")
        for page in pages
    ]

    return "\n".join(page_texts)


# ---------------------------------------------------------
# BATCH CLASSIFICATION
# ---------------------------------------------------------

class BatchDocumentClassification:

    def __init__(self):

        self.classifier = DocumentClassifier()

    def run(self) -> dict:

        results = []

        for expected_type in DOCUMENT_TYPES:

            folder = INGESTION_DIR / expected_type

            if not folder.exists():
                print(f"WARNING: Folder not found: {folder}")
                continue

            json_files = sorted(
                folder.glob("*.json")
            )

            for json_path in json_files:

                try:

                    extracted_text = load_extracted_text(
                        json_path
                    )

                    classification = self.classifier.classify(
                        extracted_text
                    )

                    result = {
                        "candidate_id": self.extract_candidate_id(
                            json_path.name
                        ),
                        "file_name": json_path.name,
                        "expected_type": expected_type,
                        **classification,
                    }

                except Exception as error:

                    result = {
                        "candidate_id": self.extract_candidate_id(
                            json_path.name
                        ),
                        "file_name": json_path.name,
                        "expected_type": expected_type,
                        "predicted_type": UNKNOWN,
                        "classification_status": "ERROR",
                        "confidence": 0.0,
                        "scores": {},
                        "evidence": [],
                        "reason": str(error),
                    }

                results.append(result)

        return self.generate_report(results)

    @staticmethod
    def extract_candidate_id(filename: str) -> str | None:

        import re

        match = re.search(
            r"CAND\d{4}",
            filename,
            re.IGNORECASE,
        )

        return match.group(0).upper() if match else None

    # -----------------------------------------------------
    # EVALUATION METRICS
    # -----------------------------------------------------

    @staticmethod
    def calculate_metrics(results: list[dict]) -> dict:

        labels = DOCUMENT_TYPES + [UNKNOWN]

        confusion_matrix = {
            expected: {
                predicted: 0
                for predicted in labels
            }
            for expected in DOCUMENT_TYPES
        }

        correct = 0
        classified = 0
        errors = 0

        for result in results:

            expected = result["expected_type"]
            predicted = result["predicted_type"]

            if result["classification_status"] == "ERROR":
                errors += 1
                continue

            if result["classification_status"] == "CLASSIFIED":
                classified += 1

            confusion_matrix[expected][predicted] += 1

            if expected == predicted:
                correct += 1

        total = len(results)
        evaluated = total - errors

        per_class = {}

        for document_type in DOCUMENT_TYPES:

            true_positive = confusion_matrix[
                document_type
            ][document_type]

            false_positive = sum(
                confusion_matrix[other][document_type]
                for other in DOCUMENT_TYPES
                if other != document_type
            )

            false_negative = sum(
                confusion_matrix[document_type][other]
                for other in labels
                if other != document_type
            )

            precision = (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive else 0.0
            )

            recall = (
                true_positive / (true_positive + false_negative)
                if true_positive + false_negative else 0.0
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )

            per_class[document_type] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "support": sum(
                    confusion_matrix[document_type].values()
                ),
            }

        accuracy = (
            correct / evaluated
            if evaluated else 0.0
        )

        macro_f1 = (
            sum(
                metrics["f1_score"]
                for metrics in per_class.values()
            ) / len(per_class)
        ) if per_class else 0.0

        uncertain = sum(
            result["predicted_type"] == UNKNOWN
            for result in results
            if result["classification_status"] != "ERROR"
        )

        return {
            "total_documents": total,
            "successfully_classified": classified,
            "uncertain_documents": uncertain,
            "processing_errors": errors,
            "correct_predictions": correct,
            "accuracy": round(accuracy, 4),
            "macro_f1_score": round(macro_f1, 4),
            "per_class_metrics": per_class,
            "confusion_matrix": confusion_matrix,
        }

    # -----------------------------------------------------
    # REPORT GENERATION
    # -----------------------------------------------------

    def generate_report(self, results: list[dict]) -> dict:

        metrics = self.calculate_metrics(results)

        report = {
            "project": "HireVerify AI",
            "task": "Phase 2.3 - Document Type Identification",
            "method": "Rule-based text classification",
            "classification_source": "Extracted PDF text",
            "evaluation_labels_source": (
                "Ingestion folder categories; used only as expected labels"
            ),
            "metrics": metrics,
            "results": results,
        }

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = (
            REPORT_DIR / "document_classification_report.json"
        )

        csv_path = (
            REPORT_DIR / "document_classification_report.csv"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            fieldnames = [
                "candidate_id",
                "file_name",
                "expected_type",
                "predicted_type",
                "classification_status",
                "confidence",
                "scores",
                "evidence",
                "reason",
            ]

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for result in results:

                row = result.copy()

                row["scores"] = json.dumps(
                    row["scores"]
                )

                row["evidence"] = json.dumps(
                    row["evidence"]
                )

                writer.writerow(row)

        return report


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("HIREVERIFY AI - DOCUMENT TYPE CLASSIFICATION")
    print("=" * 65)

    batch = BatchDocumentClassification()

    report = batch.run()

    metrics = report["metrics"]

    print("\nCLASSIFICATION SUMMARY")
    print("-" * 50)

    print(f"Total documents       : {metrics['total_documents']}")
    print(f"Classified documents  : {metrics['successfully_classified']}")
    print(f"Uncertain documents   : {metrics['uncertain_documents']}")
    print(f"Processing errors     : {metrics['processing_errors']}")
    print(f"Correct predictions   : {metrics['correct_predictions']}")

    print(
        f"Accuracy              : "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1              : "
        f"{metrics['macro_f1_score']:.4f}"
    )

    print("\nPER-CLASS METRICS")
    print("-" * 50)

    for document_type, values in metrics["per_class_metrics"].items():

        print(
            f"{document_type.capitalize():15} "
            f"| Precision: {values['precision']:.2f} "
            f"| Recall: {values['recall']:.2f} "
            f"| F1: {values['f1_score']:.2f} "
            f"| Support: {values['support']}"
        )

    print("\nUNCERTAIN OR INCORRECT DOCUMENTS")
    print("-" * 50)

    for result in report["results"]:

        incorrect = (
            result["expected_type"] != result["predicted_type"]
        )

        uncertain = (
            result["classification_status"] == "UNCERTAIN"
        )

        if incorrect or uncertain:

            print(
                f"{result['file_name']} | "
                f"Expected: {result['expected_type']} | "
                f"Predicted: {result['predicted_type']} | "
                f"Reason: {result['reason']}"
            )

    print("\nREPORTS")
    print("-" * 50)

    print(
        REPORT_DIR / "document_classification_report.json"
    )

    print(
        REPORT_DIR / "document_classification_report.csv"
    )

    print("\nClassification evaluation completed.")
