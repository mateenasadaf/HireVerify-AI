
from backend.app.ingestion.document_classifier import (
    DocumentClassifier,
    UNKNOWN,
)


def test_resume_classification():

    classifier = DocumentClassifier()

    text = """
    Candidate Resume
    Personal Information
    Technical Skills
    Academic Projects
    Application Details
    """

    result = classifier.classify(text)

    assert result["predicted_type"] == "resume"
    assert result["classification_status"] == "CLASSIFIED"
    assert len(result["evidence"]) > 0


def test_transcript_classification():

    classifier = DocumentClassifier()

    text = """
    Academic Transcript
    Student Information
    Academic Information
    Semester Results
    Final CGPA
    """

    result = classifier.classify(text)

    assert result["predicted_type"] == "transcript"
    assert result["classification_status"] == "CLASSIFIED"


def test_certificate_classification():

    classifier = DocumentClassifier()

    text = """
    Degree Certificate
    Certificate ID
    Degree Awarded
    Year of Graduation
    """

    result = classifier.classify(text)

    assert result["predicted_type"] == "certificate"
    assert result["classification_status"] == "CLASSIFIED"


def test_unknown_document():

    classifier = DocumentClassifier()

    text = """
    This document contains general information.
    No identifying document headings are present.
    """

    result = classifier.classify(text)

    assert result["predicted_type"] == UNKNOWN
    assert result["classification_status"] == "UNCERTAIN"


def test_ambiguous_document():

    classifier = DocumentClassifier()

    text = """
    Candidate Resume
    Academic Transcript
    """

    result = classifier.classify(text)

    assert result["predicted_type"] == UNKNOWN
    assert result["classification_status"] == "UNCERTAIN"


def test_empty_document():

    classifier = DocumentClassifier()

    result = classifier.classify("")

    assert result["predicted_type"] == UNKNOWN
    assert result["confidence"] == 0.0


# ---------------------------------------------------------
# Regression: real-world resumes that do not use the dataset
# template headings ("Technical Skills", "Work Experience", ...)
# were scored 0/0/0 and reported as UNKNOWN.
# ---------------------------------------------------------

REAL_WORLD_RESUME = """
JOHN DOE
john@example.com | linkedin.com/in/johndoe | github.com/johndoe
SUMMARY
Backend engineer with three years of experience building APIs.
SKILLS
Python, FastAPI, SQL, Docker
EXPERIENCE
Software Engineer, Acme Corp (2022 - Present)
EDUCATION
B.Tech Computer Science, XYZ University, 2022
PROJECTS
Resume parser
CERTIFICATIONS
AWS Cloud Practitioner
"""


def test_real_world_resume_headings_are_classified_as_resume():

    result = DocumentClassifier().classify(REAL_WORLD_RESUME)

    assert result["predicted_type"] == "resume"
    assert result["classification_status"] == "CLASSIFIED"
    assert result["scores"]["resume"] >= 3
    assert result["scores"]["transcript"] == 0
    assert result["scores"]["certificate"] == 0
    assert len(result["evidence"]) > 0


def test_single_generic_word_does_not_classify_a_document():

    # One incidental low-weight phrase must stay below the
    # minimum evidence threshold.
    result = DocumentClassifier().classify(
        "Meeting notes. Relevant experience was discussed."
    )

    assert result["predicted_type"] == UNKNOWN
    assert result["classification_status"] == "UNCERTAIN"


def test_transcript_mentioning_resume_words_stays_transcript():

    text = """
    Academic Transcript
    Student Information
    Semester Results
    Final CGPA 8.4
    Elective: Software Projects
    """

    result = DocumentClassifier().classify(text)

    assert result["predicted_type"] == "transcript"
    assert result["classification_status"] == "CLASSIFIED"


def test_certificate_mentioning_resume_words_stays_certificate():

    text = """
    Degree Certificate
    Certificate ID 12345
    Degree Awarded: B.Tech
    Year of Graduation: 2022
    Skills and projects were assessed.
    """

    result = DocumentClassifier().classify(text)

    assert result["predicted_type"] == "certificate"
    assert result["classification_status"] == "CLASSIFIED"
