import logging
from functools import lru_cache

import numpy as np
from langchain_core.documents import Document
from sklearn.metrics.pairwise import cosine_similarity


logger = logging.getLogger(__name__)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.3


def _load_documents() -> list[Document]:
    from vault.models import MasterExperience, MasterProject, MasterSkill

    experience_docs = [
        Document(
            page_content=(
                f"Role: {exp.role}\n"
                f"Company: {exp.company}\n"
                f"Location: {exp.location}\n"
                f"Description: {exp.description}"
            ),
            metadata={"type": "experience", "title": exp.role, "id": str(exp.id)},
        )
        for exp in MasterExperience.objects.all().order_by("-start_date")
    ]
    project_docs = [
        Document(
            page_content=(
                f"Project: {proj.title}\n"
                f"Tech Stack: {proj.tech_stack}\n"
                f"Description: {proj.description}\n"
                f"GitHub Username: {proj.github_username}"
            ),
            metadata={"type": "project", "title": proj.title, "id": str(proj.id)},
        )
        for proj in MasterProject.objects.all().order_by("title")
    ]
    skill_docs = [
        Document(
            page_content=(
                f"Skill: {skill.name}\n"
                f"Category: {skill.category}\n"
                f"Proficiency: {skill.proficiency_level}"
            ),
            metadata={"type": "skill", "title": skill.name, "id": str(skill.id)},
        )
        for skill in MasterSkill.objects.all().order_by("category", "name")
    ]
    return experience_docs + project_docs + skill_docs


@lru_cache(maxsize=1)
def _get_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.warning("sentence_transformers is not installed; semantic search is using fallback matching.")
        return None

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _encode_texts(texts: list[str]):
    model = _get_embedding_model()
    if model is None:
        return None
    return np.asarray(model.encode(texts))


def semantic_similarity(text_a: str, text_b: str) -> float | None:
    embeddings = _encode_texts([text_a, text_b])
    if embeddings is None:
        return None
    return float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])


def get_vector_store():
    """
    Compatibility shim retained for callers that expect this module to expose a store-like entrypoint.
    """
    return None


def add_to_vector_store(documents):
    """
    Kept for API compatibility. Search now reads directly from Django models,
    so new content becomes searchable as soon as it is saved to the database.
    """
    return None


def semantic_search(query: str, k: int = 5):
    """
    Performs local embedding-based relevance search over saved experiences, projects, and skills.
    Falls back to returning the first documents if embeddings are unavailable.
    """
    documents = _load_documents()
    if not documents:
        return []

    if not query.strip():
        return documents[:k]

    doc_texts = [doc.page_content for doc in documents]
    doc_embeddings = _encode_texts(doc_texts)
    query_embedding = _encode_texts([query])
    if doc_embeddings is None or query_embedding is None:
        return documents[:k]

    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]
    ranked_indices = np.argsort(similarities)[::-1]

    matches = []
    for idx in ranked_indices:
        if similarities[idx] <= SIMILARITY_THRESHOLD:
            continue
        matches.append(documents[idx])
        if len(matches) >= k:
            break

    return matches or [documents[idx] for idx in ranked_indices[:k]]
