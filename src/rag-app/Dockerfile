FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Устанавливаем с правильным порядком и фиксированными версиями
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    # Сначала numpy
    pip install --no-cache-dir numpy>=1.26.0 && \
    # Затем torch
    pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && \
    # Затем huggingface-hub
    pip install --no-cache-dir huggingface-hub>=0.27.1 && \
    # Затем transformers и sentence-transformers
    pip install --no-cache-dir transformers>=4.48.3 sentence-transformers>=5.2.2 && \
    # LangChain core сначала (важно!)
    pip install --no-cache-dir langchain-core==0.3.45 && \
    # Затем остальные LangChain пакеты
    pip install --no-cache-dir langchain==0.3.21 langchain-community==0.3.19 && \
    pip install --no-cache-dir langchain-chroma==0.2.2 && \
    # ChromaDB
    pip install --no-cache-dir chromadb>=1.0.9 && \
    # Остальные пакеты
    pip install --no-cache-dir pypdf>=5.4.0 markdown>=3.7.0 python-dotenv>=1.0.0 && \
    # LLM
    pip install --no-cache-dir llama-cpp-python==0.3.16

# Проверяем установку
RUN python -c "import langchain; print('LangChain version:', langchain.__version__)" && \
    python -c "from langchain.chains import RetrievalQA; print('✓ RetrievalQA imported')"

COPY *.py ./

# Устанавливаем дополнительные зависимости для API и Telegram
RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    uvicorn==0.30.0 \
    httpx==0.27.0 \
    python-telegram-bot==21.0.0 \
    pydantic==2.9.0

CMD ["python", "rag_chat.py"]