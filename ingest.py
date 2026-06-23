"""Ингест книг: парсинг, разбиение на чанки, эмбеддинг и сохранение в ChromaDB.

Запуск из командной строки:
    python ingest.py

Уже проиндексированные книги (по имени файла!) пропускаются, поэтому скрипт
можно безопасно запускать повторно
"""

import os
import sys

import chromadb
from sentence_transformers import SentenceTransformer

import config


def extract_text_pdf(path: str) -> str:
    """Извлекает текст из PDF с помощью PyMuPDF (fitz)"""
    import fitz

    parts = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(page.get_text())
    return "\n".join(parts)


def extract_text_epub(path: str) -> str:
    """Извлекает текст из EPUB с помощью ebooklib + BeautifulSoup"""
    from ebooklib import epub
    import ebooklib
    from bs4 import BeautifulSoup

    book = epub.read_epub(path)
    parts = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        parts.append(soup.get_text(separator="\n"))
    return "\n".join(parts)


def extract_text_txt(path: str) -> str:
    """Читает обычный текстовый файл"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(path: str) -> str:
    """Выбирает парсер по расширению файла"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_pdf(path)
    if ext == ".epub":
        return extract_text_epub(path)
    if ext == ".txt":
        return extract_text_txt(path)
    raise ValueError(f"Неподдерживаемый формат: {ext}")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Разбивает текст на перекрывающиеся чанки фиксированного размера"""
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def get_collection():
    """Возвращает или создает коллекцию ChromaDB"""
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
        )


def already_ingested(collection, source: str) -> bool:
    """Проверяет, есть ли уже чанки этой книги в коллекции"""
    existing = collection.get(where={"source": source}, limit=1)
    return len(existing["ids"]) > 0


def list_book_files() -> list[str]:
    """Возвращает список путей к поддерживаемым книгам в BOOKS_DIR"""
    if not os.path.isdir(config.BOOKS_DIR):
        return []
    supported = (".pdf", ".epub", ".txt")
    files = []
    for name in sorted(os.listdir(config.BOOKS_DIR)):
        if name.lower().endswith(supported):
            files.append(os.path.join(config.BOOKS_DIR, name))
    return files


def ingest(verbose: bool = True) -> dict:
    """Индексирует все новые книги и возвращает сводку по результатам"""
    files = list_book_files()
    summary = {"ingested": [], "skipped": [], "errors": [], "total_files": len(files)}

    if not files:
        if verbose:
            print(f"В папке '{config.BOOKS_DIR}' не найдено книг (PDF, EPUB, TXT).")
        return summary

    if verbose:
        print(f"Загружаю модель эмбеддингов '{config.EMBED_MODEL}'...")
    model = SentenceTransformer(config.EMBED_MODEL)
    collection = get_collection()

    for path in files:
        source = os.path.basename(path)

        if already_ingested(collection, source):
            if verbose:
                print(f"[ПРОПУСК] {source} уже проиндексирована...")
            summary["skipped"].append(source)
            continue

        try:
            if verbose:
                print(f"[ЧТЕНИЕ] {source}...")
            text = extract_text(path)
            chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

            if not chunks:
                if verbose:
                    print(f"[ПУСТО] Из {source} текст не извлечен, пропускаю...")
                summary["errors"].append((source, "текст не извлечен"))
                continue

            if verbose:
                print(f"[ЭМБЕДДИНГ] {source} дает {len(chunks)} чанков, считаю эмбеддинги...")
            embeddings = model.encode(
                [f"passage: {c}" for c in chunks], show_progress_bar=False,
                normalize_embeddings=True).tolist()

            ids = [f"{source}::{i}" for i in range(len(chunks))]
            metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]

            collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)

            if verbose:
                print(f"[ГОТОВО] {source} — добавлено {len(chunks)} чанков.")
            summary["ingested"].append(source)

        except Exception as e:
            if verbose:
                print(f"[ОШИБКА] {source}, ошибка: {e}")
            summary["errors"].append((source, str(e)))

    if verbose:
        print(
            f"\nИтог: проиндексировано {len(summary['ingested'])}, "
            f"пропущено {len(summary['skipped'])}, ошибок {len(summary['errors'])}"
            )
    return summary


if __name__ == "__main__":
    ingest(verbose=True)
    sys.exit(0)
