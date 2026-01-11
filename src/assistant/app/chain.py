from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import settings
import time
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SimpleLLMChain:
    def __init__(self):
        logger.info(f"Инициализация модели {settings.ollama_model}...")

        try:
            self.llm = Ollama(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
                temperature=settings.temperature,
                num_thread=settings.num_thread,
                num_ctx=settings.num_ctx,
                top_k=settings.top_k,
                top_p=settings.top_p,
            )

            self.prompt_template = ChatPromptTemplate.from_messages([
                ("system", """Ты - полезный AI-ассистент, который отвечает на русском языке.
Отвечай точно, информативно и дружелюбно.
ВАЖНЫЕ ПРАВИЛА:
1. Отвечай ТОЛЬКО если уверен в ответе на 100%
2. Если сомневаешься или не знаешь - так и скажи
3. НЕ выдумывай информацию
4. НЕ придумывай факты
5. Если вопрос содержит несуществующие или вымышленные понятия - скажи об этом

Твоя задача - быть точным, а не креативным."""),
                ("human", "{question}")
            ])

            self.chain = self.prompt_template | self.llm | StrOutputParser()

            # Отладка промпта
            example_question = "Тестовый вопрос для отладки"
            example_prompt = self.prompt_template.invoke({"question": example_question})
            logger.info("🎯 СТРУКТУРА ПРОМПТА:")
            logger.info("=" * 50)
            system_content = str(self.prompt_template.messages[0])
            human_content = str(self.prompt_template.messages[1])
            logger.info(f"Системный промпт: {system_content[:200]}...")
            logger.info(f"Шаблон пользователя: {human_content[:200]}")
            logger.info("-" * 30)
            logger.info("📝 ПРИМЕР ФИНАЛЬНОГО ПРОМПТА:")
            logger.info(str(example_prompt))
            logger.info("=" * 50)

            # Тестовый запрос для проверки
            logger.info("Проверка подключения к модели...")
            test_response = self.chain.invoke({"question": "Привет"})
            logger.info(f"✅ Модель {settings.ollama_model} готова к работе")
            logger.info(f"Параметры: temp={settings.temperature}, ctx={settings.num_ctx}, threads={settings.num_thread}")

        except Exception as e:
            logger.error(f"❌ Ошибка инициализации модели: {e}")
            raise

    def invoke(self, question: str) -> str:
        """Простой вызов модели"""
        try:
            start = time.time()
            logger.info(f"Запрос: '{question[:50]}...'" if len(question) > 50 else f"Запрос: '{question}'")

            response = self.chain.invoke({"question": question})
            elapsed = time.time() - start

            words = len(response.split())
            logger.info(f"Ответ за {elapsed:.1f}с (~{words/elapsed:.1f} слов/сек)")

            return response

        except Exception as e:
            error_msg = f"Ошибка при обработке запроса: {str(e)}"
            logger.error(error_msg)
            return error_msg

    def stream(self, question: str):
        """Потоковый ответ"""
        try:
            logger.info(f"Потоковый запрос: '{question[:50]}...'" if len(question) > 50 else f"Потоковый запрос: '{question}'")
            start = time.time()

            for chunk in self.chain.stream({"question": question}):
                yield chunk

            elapsed = time.time() - start
            logger.info(f"Потоковый ответ завершен за {elapsed:.1f}с")

        except Exception as e:
            error_msg = f"Ошибка в потоковом ответе: {str(e)}"
            logger.error(error_msg)
            yield error_msg

# Глобальный экземпляр
try:
    llm_chain = SimpleLLMChain()
except Exception as e:
    logger.critical(f"Не удалось инициализировать цепочку: {e}")
    llm_chain = None