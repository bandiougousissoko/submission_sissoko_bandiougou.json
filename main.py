!pip show langchain
!pip show langchain_core
!pip show langchain_openai
!pip show langchain_text_splitters
!pip show langchain_community
!pip show faiss-cpu
!pip show sentence_transformers
from dotenv import load_dotenv,find_dotenv

load_dotenv(find_dotenv())


!pip install PyPDF2
import PyPDF2
with open(r"/content/2401.08281v4.pdf", 'rb') as file:
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
print(text)


!pip install langchain_core langchain_openai

from langchain_core.messages import(
    AIMessage, # Assuming AImages was meant to be AIMessage
    HumanMessage,
    SystemMessage,
    ChatMessage
)
from langchain_openai import ChatOpenAI


!pip install langchain_text_splitters langchain_community faiss-cpu
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import pickle

# 1. Подготовка текста
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Размер чанка в символах
    chunk_overlap=200,    # Перекрытие между чанками
    separators=["\n\n", "\n", ". ", " ", ""]
)

# Предположим, у вас есть текст из предыдущего шага
documents = text_splitter.create_documents([text])
# Или если у вас много документов:
# documents = text_splitter.split_documents(loaded_documents)

# 2. Выбор модели эмбеддингов
embeddings = HuggingFaceEmbeddings(
    model_name="cointegrated/rubert-tiny2",  # Русская модель
    # Или английские:
    # model_name="sentence-transformers/all-MiniLM-L6-v2"
    model_kwargs={'device': 'cpu'},  # 'cuda' для GPU
    encode_kwargs={'normalize_embeddings': True}
)

# 3. Создание векторной базы
vectorstore = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)

# 4. Сохранение индекса
vectorstore.save_local("faiss_index")
# Или с метаданными
with open("faiss_index.pkl", "wb") as f:
    pickle.dump(vectorstore, f)

# 5. Поиск (пример использования)
query = "Какие условия договора?"
docs = vectorstore.similarity_search(query, k=3)  # Топ-3 результата

for i, doc in enumerate(docs):
    print(f"Результат {i+1}:")
    print(f"Контент: {doc.page_content[:200]}...")
    print(f"Метаданные: {doc.metadata}")
    print("-" * 50)


    import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Подготовка данных
model = SentenceTransformer('cointegrated/rubert-tiny2')

# Тексты для индексации
texts = [
    "Первый документ о финансовых отчетах...",
    "Второй документ с техническими спецификациями...",
    # ... ваши текстовые чанки
]

# 2. Создание эмбеддингов
embeddings = model.encode(texts)
embeddings_np = np.array(embeddings).astype('float32')

# 3. Создание FAISS индекса
dimension = embeddings_np.shape[1]  # 312 для rubert-tiny2

# Простой индекс (L2 расстояние)
index = faiss.IndexFlatL2(dimension)

# Для больших данных - используем индексы с кластеризацией:
# nlist = 100  # количество кластеров
# quantizer = faiss.IndexFlatL2(dimension)
# index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
# index.train(embeddings_np)

# 4. Добавление векторов в индекс
index.add(embeddings_np)

# 5. Сохранение индекса
faiss.write_index(index, "my_index.faiss")

# 6. Загрузка и поиск
index_loaded = faiss.read_index("my_index.faiss")

# Эмбеддинг запроса
query = "искать этот текст"
query_embedding = model.encode([query])
query_np = np.array(query_embedding).astype('float32')

# Поиск
k = 5  # количество ближайших соседей
distances, indices = index_loaded.search(query_np, k)

# 7. Получение результатов
for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
    print(f"Результат {i+1}:")
    print(f"Расстояние: {distance:.4f}")
    print(f"Текст: {texts[idx][:150]}...")
    print("-" * 50)


!pip install langchain langchain_core langchain_openai
import re
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama  # или OpenAI, Anthropic

class SmartRelevanceFinder:
    def __init__(self, vectorstore, llm=None):
        self.vectorstore = vectorstore
        self.llm = llm

    def expand_query(self, query: str) -> List[str]:
        """
        Расширение запроса: синонимы, реформулировки
        """
        prompt = PromptTemplate(
            input_variables=["query"],
            template="""Дай 3 разных формулировки для этого запроса, сохраняя смысл:
            Запрос: {query}

            Формулировки:
            1."""
        )

        if self.llm:
            chain = LLMChain(llm=self.llm, prompt=prompt)
            expanded = chain.run(query=query)
            queries = [query] + [q.strip() for q in expanded.split('\n') if q.strip()]
            return queries[:4]  # Оригинал + 3 расширения
        else:
            # Без LLM - простые варианты
            return [
                query,
                f"Что говорится о {query}",
                f"Информация по теме {query}",
                f"Подробности {query}"
            ]

    def find_with_query_expansion(self, query: str, top_k: int = 3) -> Dict:
        """
        Поиск с расширенными запросами
        """
        # Расширяем запрос
        expanded_queries = self.expand_query(query)
        print(f"Расширенные запросы: {expanded_queries}")

        all_results = []

        # Ищем по каждому запросу
        for eq in expanded_queries:
            docs = self.vectorstore.similarity_search(eq, k=top_k)
            for doc in docs:
                all_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'original_query': query,
                    'expanded_query': eq,
                    'score': self._calculate_relevance(doc.page_content, query)
                })

        # Убираем дубликаты и сортируем по релевантности
        unique_results = self._deduplicate_results(all_results)
        sorted_results = sorted(
            unique_results,
            key=lambda x: x['score'],
            reverse=True
        )[:top_k]

        return {
            'query': query,
            'expanded_queries': expanded_queries,
            'results': sorted_results
        }

    def _calculate_relevance(self, text: str, query: str) -> float:
        """Простая оценка релевантности"""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())

        # Jaccard similarity
        intersection = len(query_words.intersection(text_words))
        union = len(query_words.union(text_words))

        return intersection / union if union > 0 else 0

    def _deduplicate_results(self, results: List) -> List:
        """Удаление дубликатов по содержанию"""
        seen = set()
        unique = []

        for result in results:
            content_hash = hash(result['content'][:500])  # Хэшируем начало
            if content_hash not in seen:
                seen.add(content_hash)
                unique.append(result)

        return unique

# Использование
llm = Ollama(model="llama3")  # Или другая модель
smart_finder = SmartRelevanceFinder(vectorstore, llm)

result = smart_finder.find_with_query_expansion(
    "Условия расторжения договора",
    top_k=3
)

print(f"📝 Оригинальный запрос: {result['query']}")
print(f"🔍 Найдено фрагментов: {len(result['results'])}")

for i, chunk in enumerate(result['results'], 1):
    print(f"\n📄 Фрагмент {i} (релевантность: {chunk['score']:.2f}):")
    print(f"Найден по запросу: '{chunk['expanded_query']}'")
    print(f"Источник: {chunk['metadata'].get('source', 'N/A')}")
    print(f"Содержание:\n{chunk['content'][:300]}...")


    from rank_bm25 import BM25Okapi
from typing import Tuple
import numpy as np

class HybridSearch:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.bm25_index = None
        self.documents = []

    def prepare_bm25(self, documents: List[Document]):
        """Подготовка BM25 индекса"""
        self.documents = documents

        # Токенизация для BM25
        tokenized_docs = []
        for doc in documents:
            tokens = self._tokenize(doc.page_content)
            tokenized_docs.append(tokens)

        self.bm25_index = BM25Okapi(tokenized_docs)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.7  # Вес семантического поиска (0-1)
    ) -> List[Tuple[Document, float]]:
        """
        Гибридный поиск: семантический + ключевые слова
        alpha = 1: только семантический
        alpha = 0: только BM25
        """

        # 1. Семантический поиск (векторный)
        semantic_results = self.vectorstore.similarity_search_with_score(
            query,
            k=top_k*2  # Берем больше для реранкинга
        )

        # 2. Поиск по ключевым словам (BM25)
        if self.bm25_index:
            query_tokens = self._tokenize(query)
            bm25_scores = self.bm25_index.get_scores(query_tokens)

            # Нормализация BM25 scores
            if len(bm25_scores) > 0:
                bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)
        else:
            bm25_scores = np.zeros(len(semantic_results))

        # 3. Объединение результатов
        combined_results = []

        for (doc, semantic_score), idx in zip(semantic_results, range(len(semantic_results))):
            # Нормализация семантического скора (расстояние -> схожесть)
            similarity_score = 1 / (1 + semantic_score)

            if self.bm25_index:
                # Получаем индекс документа в BM25
                doc_idx = next((i for i, d in enumerate(self.documents)
                              if d.page_content == doc.page_content), -1)
                if doc_idx >= 0:
                    bm25_score = bm25_scores[doc_idx]
                else:
                    bm25_score = 0
            else:
                bm25_score = 0

            # Взвешенная комбинация
            combined_score = (alpha * similarity_score +
                            (1 - alpha) * bm25_score)

            combined_results.append((doc, combined_score, similarity_score, bm25_score))

        # Сортировка по комбинированному скору
        combined_results.sort(key=lambda x: x[1], reverse=True)

        return combined_results[:top_k]

    def _tokenize(self, text: str) -> List[str]:
        """Простая токенизация для BM25"""
        # Улучшите эту функцию для вашего языка
        return re.findall(r'\b\w+\b', text.lower())

    def search_with_explanation(
        self,
        query: str,
        top_k: int = 3
    ) -> Dict:
        """
        Поиск с объяснением почему фрагмент релевантен
        """
        results = self.hybrid_search(query, top_k)

        output = {
            'query': query,
            'results': [],
            'search_strategy': 'Гибридный (семантический + ключевые слова)'
        }

        for i, (doc, combined_score, semantic_score, bm25_score) in enumerate(results, 1):
            # Анализ почему релевантно
            explanation = self._generate_explanation(
                doc.page_content, query, semantic_score, bm25_score
            )

            result_entry = {
                'rank': i,
                'content': doc.page_content,
                'metadata': doc.metadata,
                'scores': {
                    'combined': float(combined_score),
                    'semantic': float(semantic_score),
                    'keyword': float(bm25_score)
                },
                'explanation': explanation,
                'keywords_matched': self._find_matching_keywords(doc.page_content, query)
            }

            output['results'].append(result_entry)

        return output

    def _generate_explanation(self, content: str, query: str,
                            semantic_score: float, bm25_score: float) -> str:
        """Генерация объяснения релевантности"""
        explanations = []

        if semantic_score > 0.8:
            explanations.append("Высокая семантическая схожесть с запросом")
        elif semantic_score > 0.5:
            explanations.append("Умеренная семантическая схожесть")

        if bm25_score > 0.7:
            explanations.append("Много совпадающих ключевых слов")
        elif bm25_score > 0.3:
            explanations.append("Несколько совпадающих ключевых слов")

        # Проверка конкретных терминов
        query_terms = set(self._tokenize(query))
        content_terms = set(self._tokenize(content))
        common_terms = query_terms.intersection(content_terms)

        if common_terms:
            explanations.append(f"Совпадающие термины: {', '.join(list(common_terms)[:5])}")

        return "; ".join(explanations) if explanations else "Релевантность на основе общего контекста"

    def _find_matching_keywords(self, content: str, query: str) -> List[str]:
        """Поиск конкретных совпадающих ключевых слов"""
        query_words = set(self._tokenize(query))
        content_words = set(self._tokenize(content))
        return list(query_words.intersection(content_words))

# Использование
hybrid_searcher = HybridSearch(vectorstore)

# Подготовка BM25 (нужны документы в виде списка)
documents = [...]  # Ваши документы после чанкинга
hybrid_searcher.prepare_bm25(documents)

# Поиск с объяснениями
search_result = hybrid_searcher.search_with_explanation(
    "Сроки выполнения работ и штрафные санкции",
    top_k=3
)

print(f"🔍 Запрос: {search_result['query']}")
print(f"📊 Стратегия: {search_result['search_strategy']}\n")

for result in search_result['results']:
    print(f"🏆 Ранг {result['rank']}:")
    print(f"📈 Скоры: комбинированный={result['scores']['combined']:.3f}, "
          f"семантический={result['scores']['semantic']:.3f}, "
          f"ключевые слова={result['scores']['keyword']:.3f}")
    print(f"💡 Объяснение: {result['explanation']}")
    print(f"🔑 Ключевые слова: {result['keywords_matched']}")
    print(f"📄 Содержание:\n{result['content'][:250]}...\n")
    print("-" * 80)


    from collections import deque

class ContextualSearch:
    def __init__(self, vectorstore, context_window: int = 3):
        self.vectorstore = vectorstore
        self.context_window = context_window
        self.conversation_history = deque(maxlen=context_window)

    def search_with_context(
        self,
        current_query: str,
        top_k: int = 3,
        use_history: bool = True
    ) -> Dict:
        """
        Поиск с учетом контекста разговора
        """
        # 1. Обогащение запроса историей
        if use_history and self.conversation_history:
            enriched_query = self._enrich_query_with_context(
                current_query,
                list(self.conversation_history)
            )
        else:
            enriched_query = current_query

        # 2. Поиск релевантных фрагментов
        results = self.vectorstore.similarity_search(enriched_query, k=top_k)

        # 3. Фильтрация по контекстуальной релевантности
        filtered_results = self._filter_by_context_relevance(
            results,
            current_query,
            enriched_query
        )

        # 4. Обновление истории
        self.conversation_history.append({
            'query': current_query,
            'enriched_query': enriched_query,
            'timestamp': datetime.now()
        })

        return {
            'original_query': current_query,
            'enriched_query': enriched_query,
            'results': filtered_results[:top_k],
            'context_used': list(self.conversation_history)
        }

    def _enrich_query_with_context(self, current_query: str, history: List) -> str:
        """Добавление контекста из истории к запросу"""
        # Простой метод: конкатенация
        context_text = "Предыдущие вопросы: "
        for entry in history[-2:]:  # Последние 2 записи
            context_text += f"{entry['query']}; "

        return f"{current_query} {context_text}"

    def _filter_by_context_relevance(
        self,
        results: List[Document],
        current_query: str,
        enriched_query: str
    ) -> List[Document]:
        """Фильтрация результатов по контекстуальной релевантности"""
        filtered = []

        for doc in results:
            # Проверяем релевантность как оригинальному, так и обогащенному запросу
            relevance_to_original = self._calculate_query_relevance(
                doc.page_content,
                current_query
            )
            relevance_to_enriched = self._calculate_query_relevance(
                doc.page_content,
                enriched_query
            )

            # Средняя релевантность с весом к обогащенному запросу
            context_relevance = 0.3 * relevance_to_original + 0.7 * relevance_to_enriched

            if context_relevance > 0.2:  # Порог релевантности
                # Добавляем контекстуальный скор в метаданные
                doc.metadata['context_relevance'] = context_relevance
                filtered.append(doc)

        return sorted(filtered,
                     key=lambda x: x.metadata.get('context_relevance', 0),
                     reverse=True)

    def _calculate_query_relevance(self, text: str, query: str) -> float:
        """Расчет релевантности текста запросу"""
        # Упрощенный расчет
        text_lower = text.lower()
        query_lower = query.lower()

        query_words = query_lower.split()
        matches = sum(1 for word in query_words if word in text_lower)

        return matches / len(query_words) if query_words else 0

# Использование
context_searcher = ContextualSearch(vectorstore)

# Симуляция диалога
queries = [
    "Что такое искусственный интеллект?",
    "Какие у него основные применения?",
    "А в медицине?"
]

for query in queries:
    print(f"\n🧠 Пользователь: {query}")
    result = context_searcher.search_with_context(query, top_k=2)

    print(f"📝 Обогащенный запрос: {result['enriched_query']}")
    print(f"📊 Использовано контекста: {len(result['context_used'])} предыдущих запросов")

    for i, doc in enumerate(result['results'], 1):
        print(f"\n📄 Результат {i} (контекстуальная релевантность: "
              f"{doc.metadata.get('context_relevance', 0):.2f}):")
        print(f"{doc.page_content[:150]}...")

    print("\n" + "="*80)



    from typing import List, Dict, Any
import json

class AnswerGenerator:
    def __init__(self, model_type="local", model_name=None):
        """
        Инициализация генератора ответов

        Args:
            model_type: 'local', 'openai', 'anthropic', 'google', 'yandex'
            model_name: название конкретной модели
        """
        self.model_type = model_type
        self.model_name = model_name or self._get_default_model(model_type)
        self.setup_model()

    def _get_default_model(self, model_type):
        defaults = {
            'local': 'llama3.1',  # Для Ollama
            'openai': 'gpt-4o-mini',
            'anthropic': 'claude-3-haiku-20240307',
            'google': 'gemini-1.5-flash',
            'yandex': 'yandexgpt-lite'
        }
        return defaults.get(model_type, 'llama3.1')

    def setup_model(self):
        """Настройка модели в зависимости от типа"""
        if self.model_type == 'local':
            self.setup_local_model()
        elif self.model_type == 'openai':
            self.setup_openai()
        elif self.model_type == 'anthropic':
            self.setup_anthropic()
        elif self.model_type == 'google':
            self.setup_google()
        elif self.model_type == 'yandex':
            self.setup_yandex()

    def setup_local_model(self):
        """Настройка локальной модели через Ollama"""
        try:
            from langchain_community.llms import Ollama
            self.llm = Ollama(
                model=self.model_name,
                temperature=0.3,
                num_predict=1024,
                top_p=0.9
            )
            print(f"✅ Локальная модель {self.model_name} загружена")
        except ImportError:
            print("⚠️ Ollama не установлен. Установите: pip install ollama")
            self.llm = None

    def setup_openai(self):
        """Настройка OpenAI API"""
        try:
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(
                model=self.model_name,
                temperature=0.3,
                max_tokens=1000
            )
            print(f"✅ OpenAI модель {self.model_name} подключена")
        except ImportError:
            print("⚠️ langchain-openai не установлен")
            self.llm = None

    def generate_answer(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        include_sources: bool = True,
        language: str = "russian"
    ) -> Dict[str, Any]:
        """
        Генерация ответа на основе контекста

        Args:
            question: вопрос пользователя
            context_chunks: список релевантных фрагментов
            include_sources: включать ли ссылки на источники
            language: язык ответа

        Returns:
            Словарь с ответом и метаданными
        """
        if not self.llm:
            return {"error": "Модель не инициализирована"}

        # 1. Подготовка контекста
        formatted_context = self._format_context(context_chunks)

        # 2. Создание промпта
        prompt = self._create_prompt(
            question=question,
            context=formatted_context,
            include_sources=include_sources,
            language=language
        )

        # 3. Генерация ответа
        try:
            response = self.llm.invoke(prompt)
            answer_text = response.content if hasattr(response, 'content') else str(response)

            # 4. Постобработка ответа
            processed_answer = self._postprocess_answer(
                answer_text,
                context_chunks if include_sources else None
            )

            return {
                "answer": processed_answer["answer"],
                "sources": processed_answer["sources"],
                "confidence": self._calculate_confidence(answer_text, context_chunks),
                "context_used": len(context_chunks),
                "model": self.model_name,
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            return {
                "error": f"Ошибка генерации: {str(e)}",
                "fallback_answer": self._create_fallback_answer(question, context_chunks)
            }

    def _format_context(self, chunks: List[Dict]) -> str:
        """Форматирование контекстных фрагментов"""
        formatted = []

        for i, chunk in enumerate(chunks, 1):
            content = chunk.get('content', '')[:1500]  # Обрезаем слишком длинные
            source = chunk.get('metadata', {}).get('source', 'Документ')
            page = chunk.get('metadata', {}).get('page', 'N/A')

            formatted.append(
                f"[Фрагмент {i}] Источник: {source}, Страница: {page}\n"
                f"{content}\n"
                f"{'-'*40}"
            )

        return "\n".join(formatted)

    def _create_prompt(
        self,
        question: str,
        context: str,
        include_sources: bool,
        language: str
    ) -> str:
        """Создание промпта для модели"""

        base_prompt = f"""Ты - полезный ассистент, который отвечает на вопросы на основе предоставленного контекста.

КОНТЕКСТ:
{context}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{question}

ИНСТРУКЦИИ:
1. Ответь на вопрос ТОЛЬКО на основе предоставленного контекста.
2. Если в контексте нет информации для ответа, скажи "В предоставленных документах нет информации по этому вопросу."
3. Будь точным и используй информацию из контекста.
4. Отвечай на языке: {language}
"""

        if include_sources:
            base_prompt += """
5. В конце ответа укажи источники информации в формате [Источник: название, Страница: номер].
6. Если используешь информацию из нескольких фрагментов, укажи все соответствующие источники.
"""

        base_prompt += """
ПОЛЕЗНЫЕ ФОРМАТЫ:
- Для перечислений используй маркеры
- Для важной информации используй **жирный текст**
- Для цитирования конкретных цифр или фраз укажи источник

ОТВЕТ:
"""

        return base_prompt

    def _postprocess_answer(self, answer: str, sources: List = None) -> Dict:
        """Постобработка ответа: извлечение источников, форматирование"""

        # Извлекаем источники из ответа, если они есть
        extracted_sources = []
        if sources:
            for chunk in sources:
                source_info = {
                    'source': chunk.get('metadata', {}).get('source', 'Неизвестно'),
                    'page': chunk.get('metadata', {}).get('page', 'N/A'),
                    'relevance_score': chunk.get('score', 0) if 'score' in chunk else None
                }
                extracted_sources.append(source_info)

        # Очищаем ответ от лишних инструкций
        answer_clean = answer.strip()

        # Удаляем возможные повторения промпта
        unwanted_phrases = ["ОТВЕТ:", "Ответ:", "КОНТЕКСТ:", "ИНСТРУКЦИИ:"]
        for phrase in unwanted_phrases:
            if phrase in answer_clean:
                answer_clean = answer_clean.split(phrase)[-1].strip()

        return {
            "answer": answer_clean,
            "sources": extracted_sources
        }

    def _calculate_confidence(self, answer: str, context_chunks: List) -> float:
        """Расчет уверенности в ответе"""
        if not answer or "нет информации" in answer.lower():
            return 0.0

        # Простая эвристика: длина ответа и наличие ключевых слов
        confidence = min(len(answer) / 1000, 1.0)  # Нормализуем по длине

        # Проверяем, есть ли в ответе информация из контекста
        context_keywords = set()
        for chunk in context_chunks[:3]:
            content = chunk.get('content', '')[:100].lower().split()
            context_keywords.update(content[:10])  # Берем первые 10 слов

        answer_words = set(answer.lower().split())
        overlap = len(context_keywords.intersection(answer_words))

        if overlap > 3:
            confidence += 0.2
        elif overlap > 0:
            confidence += 0.1

        return min(confidence, 1.0)

    def _create_fallback_answer(self, question: str, context_chunks: List) -> str:
        """Создание ответа при ошибке модели"""
        if context_chunks:
            # Берем самый релевантный фрагмент
            best_chunk = max(
                context_chunks,
                key=lambda x: x.get('score', 0) if 'score' in x else 0
            )

            return (
                f"На основе документа '{best_chunk.get('metadata', {}).get('source', 'источника')}' "
                f"можно сказать: {best_chunk.get('content', '')[:300]}..."
            )
        else:
            return "К сожалению, не удалось найти информацию для ответа на ваш вопрос."


            class MultiModelRouter:
    """Роутер между разными моделями в зависимости от сложности"""

    def __init__(self):
        self.models = {}
        self.setup_model_registry()
        self.classifier = self.setup_classifier()

    def setup_model_registry(self):
        """Реестр доступных моделей"""
        self.models = {
            "simple": {  # Для простых фактологических вопросов
                "name": "llama3.1:8b",
                "max_tokens": 512,
                "temperature": 0.1
            },
            "detailed": {  # Для сложных аналитических вопросов
                "name": "llama3.1:70b",
                "max_tokens": 1024,
                "temperature": 0.3
            },
            "creative": {  # Для творческих задач
                "name": "mixtral:8x7b",
                "max_tokens": 2048,
                "temperature": 0.7
            },
            "fast": {  # Для максимальной скорости
                "name": "phi3:mini",
                "max_tokens": 256,
                "temperature": 0.1
            }
        }

    def setup_classifier(self):
        """Простой классификатор сложности вопроса"""
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        import joblib

        # Пример тренировочных данных (в реальности нужна настоящая тренировка)
        training_data = [
            ("сколько стоит", "simple"),
            ("какая цена", "simple"),
            ("когда будет", "simple"),
            ("проанализируй преимущества", "detailed"),
            ("сравни характеристики", "detailed"),
            ("опиши процесс", "detailed"),
            ("придумай название", "creative"),
            ("сгенерируй идеи", "creative"),
            ("как быстро", "fast"),
            ("кратко объясни", "fast")
        ]

        # Здесь была бы реальная модель, но для примера:
        return lambda x: self._rule_based_classifier(x)

    def _rule_based_classifier(self, question: str) -> str:
        """Правила для классификации"""
        question_lower = question.lower()

        # Список триггеров для каждого типа
        simple_triggers = ['сколько', 'когда', 'где', 'кто', 'что такое', 'какая цена']
        detailed_triggers = ['проанализируй', 'сравни', 'объясни почему', 'каковы причины', 'оцени']
        creative_triggers = ['придумай', 'сгенерируй', 'предложи идеи', 'как улучшить', 'инновационный']
        fast_triggers = ['кратко', 'быстро', 'срочно', 'в двух словах', 'суть']

        if any(trigger in question_lower for trigger in fast_triggers):
            return "fast"
        elif any(trigger in question_lower for trigger in creative_triggers):
            return "creative"
        elif any(trigger in question_lower for trigger in detailed_triggers):
            return "detailed"
        elif any(trigger in question_lower for trigger in simple_triggers):
            return "simple"
        else:
            # По умолчанию определяем по длине вопроса
            if len(question.split()) > 10:
                return "detailed"
            else:
                return "simple"

    def route_and_generate(
        self,
        question: str,
        context_chunks: List[Dict],
        force_model: str = None
    ) -> Dict:
        """Роутинг вопроса и генерация ответа"""

        # 1. Определяем подходящую модель
        if force_model and force_model in self.models:
            model_type = force_model
        else:
            model_type = self.classifier(question)

        model_config = self.models[model_type]

        print(f"🔀 Выбрана модель: {model_config['name']} ({model_type})")

        # 2. Настраиваем генератор для выбранной модели
        generator = AnswerGenerator(model_type="local")

        # 3. Адаптируем параметры генерации
        if hasattr(generator.llm, 'temperature'):
            generator.llm.temperature = model_config['temperature']

        # 4. Генерируем ответ
        answer = generator.generate_answer(
            question=question,
            context_chunks=context_chunks,
            include_sources=True
        )

        # 5. Добавляем информацию о модели
        answer["model_used"] = model_config['name']
        answer["model_type"] = model_type
        answer["routing_reason"] = self._explain_routing(question, model_type)

        return answer

    def _explain_routing(self, question: str, model_type: str) -> str:
        """Объяснение выбора модели"""
        explanations = {
            "simple": "Простые фактологические вопросы",
            "detailed": "Сложные аналитические вопросы",
            "creative": "Творческие и генеративные задачи",
            "fast": "Требования к скорости ответа"
        }

        return explanations.get(model_type, "Автоматический выбор на основе эвристик")

# Использование
router = MultiModelRouter()

# Примеры разных типов вопросов
questions = [
    "Сколько дней дается на оплату по договору?",
    "Проанализируй преимущества и недостатки предложенных условий",
    "Придумай креативное название для нового продукта",
    "Кратко: какие основные условия договора?"
]

# Замените [...] на фактические фрагменты контекста или пустой список.
# Например, если у вас есть переменная `docs` из предыдущего шага:
# context_chunks = [{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]
context_chunks = [] # Ваши контекстные фрагменты

for question in questions:
    print(f"\n{'='*60}")
    print(f"❓ Вопрос: {question}")

    result = router.route_and_generate(question, context_chunks)

    if "error" not in result:
        print(f"🤖 Модель: {result['model_used']}")
        print(f"📋 Причина выбора: {result['routing_reason']}")
        print(f"📊 Уверенность: {result['confidence']:.2%}")
        print(f"\n💬 Ответ:\n{result['answer'][:300]}...")
    else:
        print(f"❌ Ошибка: {result['error']}")

