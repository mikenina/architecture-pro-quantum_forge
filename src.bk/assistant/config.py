import os

class Settings:
    def __init__(self):
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))
        self.num_thread = int(os.getenv("OLLAMA_NUM_THREAD", "12"))
        self.top_k = int(os.getenv("OLLAMA_TOP_K", "20"))
        self.top_p = float(os.getenv("OLLAMA_TOP_P", "0.8"))
        self.num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

        debug_str = os.getenv("DEBUG", "false").lower()
        self.debug = debug_str in ("true", "1", "yes")

        self.api_url = os.getenv("API_URL", "http://assistant-app:8000")
        self.api_timeout = int(os.getenv("API_TIMEOUT", "60"))

        self.telegram_token = os.getenv("TELEGRAM_TOKEN", "")
        if not self.telegram_token:
            print("TELEGRAM_TOKEN не установлен!")
            print("Создайте .env.local файл с TELEGRAM_TOKEN=ваш_токен")
            print("Или установите переменную окружения")

        # index+RAG
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "384"))
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "400"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "80"))
        self.data_dir = os.getenv("DATA_DIR", "/app/data/raw")
        self.processed_dir = os.getenv("PROCESSED_DIR", "/app/data/processed")
        self.vector_store_dir = os.getenv("VECTOR_STORE_DIR", "/app/vector_store")

settings = Settings()