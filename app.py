# ================================
# IMPORTS
# ================================
import os
import re
import json
import uuid
import asyncio
from datetime import datetime

import redis
import mysql.connector

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder


# ================================
# LOAD ENV
# ================================
load_dotenv()


# ================================
# FASTAPI
# ================================
app = FastAPI(title="Production RAG API")


# ================================
# REDIS (CACHE + MEMORY)
# ================================
redis_client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)


# ================================
# MYSQL (POOLING)
# ================================
db_pool = mysql.connector.pooling.MySQLConnectionPool(
    pool_name="rag_pool",
    pool_size=10,
    host=os.getenv("DB_HOST"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    database=os.getenv("DB_NAME")
)

def get_cursor():
    conn = db_pool.get_connection()
    return conn, conn.cursor(dictionary=True)


# ================================
# CONFIG
# ================================
CACHE_TTL = 3600
MEMORY_TTL = 86400
MAX_HISTORY = 10

# Limit concurrent LLM calls
llm_semaphore = asyncio.Semaphore(3)


# ================================
# LOAD MODELS (ONCE)
# ================================
print("🔄 Loading models...")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en",
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-4-v2")

llm = ChatOllama(model="mistral", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a market research expert.

Chat History:
{history}

Context (from documents):
{context}

Question:
{question}

==============================
STRICT INSTRUCTIONS (MANDATORY)
==============================

1. Answer ONLY what is asked.
2. DO NOT add extra information (e.g., CAGR, market size, players) unless explicitly requested.
3. DO NOT assume, estimate, or guess any value.
4. ONLY use information explicitly present in the provided context.
5. If the required data is missing, respond EXACTLY with:
   "Not available in data"
6. If multiple values exist, choose the most relevant and recent one.
7. Keep the answer concise and factual.

==============================
SPECIAL RULES
==============================

- For CAGR questions:
  → Return ONLY the CAGR value with timeframe (if available)

- For market size questions:
  → Return ONLY the market size with year

- For key players:
  → Return ONLY company names (no extra explanation)

- For summaries:
  → Maximum 5 lines, no extra assumptions

==============================
OUTPUT FORMAT
==============================

- No explanations unless asked
- No assumptions
- No extra metrics
- No hallucinations

Answer:
""")

chain = prompt | llm | StrOutputParser()

print("✅ Models loaded")


# ================================
# CACHE
# ================================
def normalize(q):
    return q.lower().strip()

def get_cache(q, session_id):
    return redis_client.get(f"cache:{session_id}:{normalize(q)}")

def set_cache(q, ans, session_id):
    redis_client.setex(
        f"cache:{session_id}:{normalize(q)}",
        CACHE_TTL,
        ans
    )


# ================================
# MEMORY
# ================================
def get_history(session_id):
    h = redis_client.get(f"history:{session_id}")
    return json.loads(h) if h else []

def save_history(session_id, history):
    redis_client.setex(
        f"history:{session_id}",
        MEMORY_TTL,
        json.dumps(history[-MAX_HISTORY:])
    )


# ================================
# SESSION
# ================================
def create_session(username):
    return f"{username}:{uuid.uuid4().hex[:8]}"


# ================================
# FILTERS (MYSQL)
# ================================
def extract_filters(query):
    filters = {}
    year = re.search(r"\b(20\d{2})\b", query)
    if year:
        filters["publish_year"] = int(year.group(1))
    return filters


def get_filtered_ids(filters):
    if not filters:
        return None

    conn, cursor = get_cursor()

    try:
        cursor.execute(
            "SELECT id FROM reports WHERE publish_year=%s",
            (filters["publish_year"],)
        )
        rows = cursor.fetchall()
        return [str(r["id"]) for r in rows]
    finally:
        cursor.close()
        conn.close()


# ================================
# RAG PIPELINE (SYNC)
# ================================
def rag_pipeline(query, session_id):

    # 1. CACHE
    cached = get_cache(query, session_id)
    if cached:
        return cached

    # 2. MEMORY
    history = get_history(session_id)
    history_text = "\n".join(history[-6:])

    # 3. FILTER
    filters = extract_filters(query)
    ids = get_filtered_ids(filters)

    # 4. RETRIEVAL
    docs = vectorstore.similarity_search(query, k=10)

    if ids:
        docs = [d for d in docs if str(d.metadata.get("id")) in ids]

    # 5. RERANK
    if docs:
        pairs = [(query, d.page_content[:300]) for d in docs]
        scores = reranker.predict(pairs)

        docs = [
            d for d, _ in sorted(
                zip(docs, scores),
                key=lambda x: x[1],
                reverse=True
            )[:3]
        ]

    # 6. CONTEXT
    context = "\n\n".join([d.page_content[:400] for d in docs])

    # 7. LLM
    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": query
    })

    # 8. SAVE
    set_cache(query, response, session_id)

    history.append(f"User: {query}")
    history.append(f"Bot: {response}")
    save_history(session_id, history)

    return response


# ================================
# ASYNC WRAPPER
# ================================
async def run_rag(query, session_id):
    loop = asyncio.get_event_loop()

    async with llm_semaphore:
        result = await loop.run_in_executor(
            None,
            rag_pipeline,
            query,
            session_id
        )

    return result


# ================================
# API SCHEMAS
# ================================
class LoginRequest(BaseModel):
    username: str

class QueryRequest(BaseModel):
    query: str
    session_id: str


# ================================
# ROUTES
# ================================
@app.get("/")
async def home():
    return {"status": "RAG API running 🚀"}


@app.post("/login")
async def login(data: LoginRequest):
    return {"session_id": create_session(data.username)}


@app.post("/ask")
async def ask(data: QueryRequest):

    try:
        answer = await asyncio.wait_for(
            run_rag(data.query, data.session_id),
            timeout=60
        )
        return {"answer": answer}

    except asyncio.TimeoutError:
        return {"answer": "⚠️ Request timed out"}