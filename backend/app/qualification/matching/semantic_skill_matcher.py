
"""
HireVerify AI
Phase 3.5.8
Semantic Technical Skill Similarity

Uses Sentence Transformers to identify potentially related skills.

Semantic similarity is advisory only. It does not establish
that two skills are equivalent or that a candidate possesses
a required qualification.
"""

from functools import lru_cache
from typing import Any

from sentence_transformers import SentenceTransformer
from sentence_transformers import util


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Similarity thresholds are deliberately conservative.
HIGH_SIMILARITY_THRESHOLD = 0.75
LOW_SIMILARITY_THRESHOLD = 0.55


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@lru_cache(maxsize=1)
def _load_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
) -> SentenceTransformer:
    """
    Load the embedding model lazily.

    The model is loaded only when semantic comparison is needed.
    The cache prevents repeated model initialization.
    """
    return SentenceTransformer(model_name)


# --------------------------------------------------
# TEXT VALIDATION
# --------------------------------------------------

def _validate_skill_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string."
        )

    return value.strip()


# --------------------------------------------------
# SEMANTIC SIMILARITY
# --------------------------------------------------

def calculate_skill_similarity(
    job_skill: str,
    candidate_skill: str,
    model_name: str = DEFAULT_MODEL_NAME,
) -> float:
    """
    Calculate cosine similarity between two skill descriptions.

    Returns a score between 0.0 and 1.0.

    This score represents textual semantic similarity,
    not qualification equivalence.
    """

    job_skill = _validate_skill_text(
        job_skill,
        "job_skill",
    )

    candidate_skill = _validate_skill_text(
        candidate_skill,
        "candidate_skill",
    )

    model = _load_embedding_model(model_name)

    embeddings = model.encode(
        [job_skill, candidate_skill],
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    similarity = util.cos_sim(
        embeddings[0],
        embeddings[1],
    ).item()

    return max(0.0, min(1.0, float(similarity)))


# --------------------------------------------------
# SEMANTIC MATCH CLASSIFICATION
# --------------------------------------------------

def classify_skill_similarity(
    similarity: float,
) -> str:
    """
    Classify semantic similarity conservatively.

    High and moderate similarity both require human review.
    Low similarity is not treated as a potential match.
    """

    if not isinstance(similarity, (int, float)):
        raise TypeError("similarity must be numeric.")

    if not 0.0 <= similarity <= 1.0:
        raise ValueError(
            "similarity must be between 0.0 and 1.0."
        )

    if similarity >= HIGH_SIMILARITY_THRESHOLD:
        return "high"

    if similarity >= LOW_SIMILARITY_THRESHOLD:
        return "moderate"

    return "low"


# --------------------------------------------------
# PUBLIC SEMANTIC MATCHING FUNCTION
# --------------------------------------------------

def find_semantic_skill_match(
    job_skill: str,
    candidate_skill: str,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """
    Compare a job requirement against one candidate skill.

    Returns the similarity score and classification.
    Does not independently confirm a qualification.
    """

    similarity = calculate_skill_similarity(
        job_skill=job_skill,
        candidate_skill=candidate_skill,
        model_name=model_name,
    )

    classification = classify_skill_similarity(
        similarity
    )

    return {
        "job_skill": job_skill.strip(),
        "candidate_skill": candidate_skill.strip(),
        "similarity": round(similarity, 4),
        "classification": classification,
        "requires_review": classification in {
            "high",
            "moderate",
        },
    }
