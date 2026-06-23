"""Gradio-интерфейс генератора сценариев видео на основе RAG"""

import chromadb
import gradio as gr

import config
from generator import generate_script
from ingest import ingest
from retriever import retrieve, group_by_source

def _get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
        )


def library_stats() -> tuple[str, str]:
    """Возвращает (список книг, строку со статистикой) для вкладки 'Библиотека'"""
    try:
        collection = _get_collection()
        total_chunks = collection.count()
        sources: dict[str, int] = {}
        if total_chunks > 0:
            data = collection.get(include=["metadatas"])
            for meta in data["metadatas"]:
                src = meta.get("source", "неизвестно")
                sources[src] = sources.get(src, 0) + 1
    except Exception as e:
        return f"Не удалось прочитать библиотеку: {e}", ""

    if not sources:
        books_md = (
            "_Библиотека пуста._\n\n"
            "Положите книги (PDF, EPUB, TXT) в папку books и нажмите"
            "**«Переиндексировать библиотеку»**."
        )
    else:
        lines = ["### Проиндексированные книги\n"]
        for src in sorted(sources):
            lines.append(f"- **{src}** - {sources[src]} чанков")
        books_md = "\n".join(lines)

    stats_md = f"**Всего книг:** {len(sources)}  |  **Всего чанков в базе:** {total_chunks}"
    return books_md, stats_md


def reindex() -> tuple[str, str, str]:
    """Запускает индексацию и возвращает обновленную статистику + лог."""
    summary = ingest(verbose=False)
    log_lines = []
    if summary["ingested"]:
        log_lines.append("Добавлено: " + ", ".join(summary["ingested"]))
    if summary["skipped"]:
        log_lines.append("Пропущено (уже в базе): " + ", ".join(summary["skipped"]))
    if summary["errors"]:
        errs = ", ".join(f"{s} ({m})" for s, m in summary["errors"])
        log_lines.append("Ошибки: " + errs)
    if not log_lines:
        log_lines.append("В папке books не найдено книг.")

    books_md, stats_md = library_stats()
    return books_md, stats_md, "\n\n".join(log_lines)


def _format_sources(chunks: list[dict]) -> str:
    """Готовит markdown для блока 'Источники'"""
    if not chunks:
        return "_Источники не использовались._"
    grouped = group_by_source(chunks)
    lines = []
    for src in sorted(grouped):
        items = grouped[src]
        avg_score = sum(c["score"] for c in items) / len(items)
        lines.append(
            f"- **{src}** — использовано {len(items)} чанков "
            f"(средняя релевантность: {avg_score})"
        )
    return "\n".join(lines)


def run_generation(topic: str):
    """Генератор статусов и результата для кнопки 'Создать сценарий'.

    Yuild'ит кортежи (статус, сценарий_markdown, источники_markdown).
    """
    topic = (topic or "").strip()
    if not topic:
        yield "Введите тему видео.", "", "_Источники не использовались._"
        return

    yield "Ищем в библиотеке...", "", "_Источники не использовались._"
    chunks = retrieve(topic, config.TOP_K)

    if not chunks:
        msg = (
            "По вашей теме не нашлось релевантного материала в библиотеке.\n\n"
            "Попробуйте переформулировать тему или добавить книги во вкладке "
            "**«Библиотека»**."
            )
        yield "Готово", msg, "_Источники не использовались._"
        return

    sources_md = _format_sources(chunks)
    yield "Пишем сценарий...", "", sources_md
    script = generate_script(topic, chunks)

    yield "Готово", script, sources_md


CUSTOM_CSS = """
.gradio-container { max-width: 900px !important; margin: auto !important; }
#header { text-align: center; margin-bottom: 0.5rem; }
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown("# Генератор сценариев", elem_id="header")

        with gr.Tabs():
            with gr.Tab("Сценарий"):
                topic = gr.Textbox(
                    label="Тема вашего видео",
                    placeholder="Например: Как формируются привычки и как их менять",
                    lines=4
                    )
                generate_btn = gr.Button("Создать сценарий", variant="primary")
                status = gr.Markdown("")
                output = gr.Markdown("")

                with gr.Accordion("Источники", open=False):
                    sources_out = gr.Markdown("_Пока ничего не сгенерировано._")

                generate_btn.click(
                    fn=run_generation,
                    inputs=[topic],
                    outputs=[status, output, sources_out]
                    )

            with gr.Tab("Библиотека"):
                init_books, init_stats = library_stats()
                stats_out = gr.Markdown(init_stats)
                reindex_btn = gr.Button("Переиндексировать библиотеку", variant="secondary")
                reindex_log = gr.Markdown("")
                books_out = gr.Markdown(init_books)

                reindex_btn.click(
                    fn=reindex, inputs=[], outputs=[books_out, stats_out, reindex_log]
                    )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=8080)
