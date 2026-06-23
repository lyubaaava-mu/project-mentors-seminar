"""Поиск по векторному хранилищу: возвращает наиболее релевантные чанки"""

from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

import config


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Загружает модель эмбеддингов один раз"""
    return SentenceTransformer(config.EMBED_MODEL)


def _get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
        )


def retrieve(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """Ищет релевантные чанки.

    Возвращает список словарей вида:
        {"text": str, "source": str, "chunk_index": int, "score": float}

    Чанки с косинусной близостью ниже config.SIMILARITY_THRESHOLD отбрасываются.
    Результаты отсортированы по убыванию близости
    """
    query = (query or "").strip()
    if not query:
        return []

    collection = _get_collection()
    if collection.count() == 0:
        return []

    model = _get_model()
    query_emb = model.encode([f"query: {query}"], normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_emb,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
        )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    chunks = []
    for text, meta, dist in zip(docs, metas, dists):
        similarity = 1.0 - dist
        if similarity < config.SIMILARITY_THRESHOLD:
            continue
        chunks.append(
            {
                "text": text,
                "source": meta.get("source", "неизвестно"),
                "chunk_index": meta.get("chunk_index", -1),
                "score": round(similarity, 4)
                }
                )

    return chunks


def group_by_source(chunks: list[dict]) -> dict[str, list[dict]]:
    """Группирует чанки по книге-источнику"""
    grouped: dict[str, list[dict]] = {}
    for ch in chunks:
        grouped.setdefault(ch["source"], []).append(ch)
    return grouped
