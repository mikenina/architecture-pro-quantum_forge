from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.chain import SimpleLLMChain
from fastapi.responses import StreamingResponse
import uvicorn
import os

app = FastAPI(title="Local LLM Chat API")
chain = SimpleLLMChain()

class QuestionRequest(BaseModel):
    question: str
    stream: bool = False

@app.get("/")
def read_root():
    return {"message": "LLM Chat API is running", "model": chain.llm.model}

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """Основной эндпоинт для вопросов"""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if request.stream:
        return StreamingResponse(
            chain.stream(request.question),
            media_type="text/plain"
        )
    else:
        response = chain.invoke(request.question)
        return {
            "question": request.question,
            "response": response,
            "model": chain.llm.model
        }

@app.get("/health")
def health_check():
    """Проверка здоровья и подключения к Ollama"""
    try:
        # Простой запрос для проверки
        test_response = chain.invoke("Ответь одним словом: 'ок'")
        return {
            "status": "healthy",
            "model": chain.llm.model,
            "ollama_connected": True
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "ollama_connected": False
        }

@app.get("/model-info")
def get_model_info():
    """Получить информацию о текущей модели"""
    try:
        return {
            "status": "success",
            "model": chain.llm.model,
            "temperature": chain.llm.temperature,
            "base_url": chain.llm.base_url,
            "parameters": {
                "num_thread": getattr(chain.llm, 'num_thread', 'default'),
                "num_ctx": getattr(chain.llm, 'num_ctx', 'default'),
                "top_k": getattr(chain.llm, 'top_k', 'default'),
                "top_p": getattr(chain.llm, 'top_p', 'default'),
            }
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)