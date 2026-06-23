"""Конфигурация приложения: пути, модели, настройки чанкинга"""

# Папка с книгами пользователя (PDF, EPUB, TXT)
BOOKS_DIR = "books/"

# Папка хранилища ChromaDB (создается автоматически)
CHROMA_DIR = "chroma_db/"

# Название коллекции в ChromaDB
COLLECTION_NAME = "books"

# Модель LLM в Ollama
OLLAMA_MODEL = "qwen3:8b"

# Модель эмбеддингов (с поддержкой русского языка)
EMBED_MODEL = "intfloat/multilingual-e5-small"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 12
SIMILARITY_THRESHOLD = 0.3
