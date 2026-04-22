# ================================
# IMPORTS
# ================================
import os
import re
import json
import uuid
import asyncio

import redis
import mysql.connector

from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from passlib.context import CryptContext
from jose import JWTError, jwt
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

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
app = FastAPI(title="Enterprise RAG API")

# ================================
# AUTH CONFIG
# ================================
SECRET_KEY = os.getenv("SECRET_KEY", "supersecretkey")
ALGORITHM = "HS256"

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

# ================================
# REDIS
# ================================
redis_client = redis.Redis(host="localhost", port=6379, decode_responses=True)

# ================================
# MYSQL POOL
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
llm_semaphore = asyncio.Semaphore(3)

# ================================
# LOAD MODELS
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

llm = ChatOllama(model="tinyllama", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a market research expert.

STRICT RULES:
- Answer ONLY from context
- If data not found → say: "Not available in data"
- DO NOT guess
- Keep answer concise (max 4-5 lines)

Chat History:
{history}

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | llm | StrOutputParser()

print("✅ Models loaded")

# ================================
# AUTH FUNCTIONS
# ================================
def hash_password(password):
    return pwd_context.hash(password)

def verify_password(password, hashed):
    return pwd_context.verify(password, hashed)

def create_token(data: dict):
    return jwt.encode(data, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(token: str):
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        return None

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    payload = verify_token(credentials.credentials)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload["username"]

# ================================
# CACHE
# ================================
def normalize(q):
    return q.lower().strip()

def get_cache(q, session_id):
    return redis_client.get(f"cache:{session_id}:{normalize(q)}")

def set_cache(q, ans, session_id):
    redis_client.setex(f"cache:{session_id}:{normalize(q)}", CACHE_TTL, ans)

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
# FILTER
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
# RAG PIPELINE
# ================================
def rag_pipeline(query, session_id):

    cached = get_cache(query, session_id)
    if cached:
        return cached

    history = get_history(session_id)
    history_text = "\n".join(history[-6:])

    filters = extract_filters(query)
    ids = get_filtered_ids(filters)

    docs = vectorstore.similarity_search(query, k=10)

    if ids:
        docs = [d for d in docs if str(d.metadata.get("id")) in ids]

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

    context = "\n\n".join([d.page_content[:400] for d in docs])

    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": query
    })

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
        return await loop.run_in_executor(
            None,
            rag_pipeline,
            query,
            session_id
        )

# ================================
# REQUEST MODELS
# ================================
class RegisterRequest(BaseModel):
    username: str
    password: str

class LoginRequest(BaseModel):
    username: str
    password: str

class QueryRequest(BaseModel):
    query: str
    session_id: str

# ================================
# ROUTES
# ================================
@app.get("/")
def home():
    return {"status": "RAG API running 🚀"}

# ================================
# REGISTER (FIXED)
# ================================
@app.post("/register")
def register(data: RegisterRequest):
    conn, cursor = get_cursor()
    try:
        print("👉 Register attempt:", data.username)

        cursor.execute("SELECT id FROM users WHERE username=%s", (data.username,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="User already exists")

        try:
            hashed = hash_password(data.password)
        except Exception as e:
            print("❌ HASH ERROR:", str(e))
            raise HTTPException(status_code=500, detail="Password hashing failed")

        cursor.execute(
            "INSERT INTO users (username, password) VALUES (%s, %s)",
            (data.username, hashed)
        )
        conn.commit()

        print("✅ User inserted successfully")

        return {"message": "User registered successfully"}

    except Exception as e:
        print("❌ REGISTER ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        cursor.close()
        conn.close()

# ================================
# LOGIN
# ================================
@app.post("/login")
def login(data: LoginRequest):
    conn, cursor = get_cursor()
    try:
        print("👉 Login attempt:", data.username)

        cursor.execute("SELECT * FROM users WHERE username=%s", (data.username,))
        user = cursor.fetchone()

        print("👉 DB result:", user)

        if not user:
            raise HTTPException(status_code=404, detail="User not found")

        if not verify_password(data.password, user["password"]):
            raise HTTPException(status_code=401, detail="Invalid password")

        token = create_token({"username": data.username})
        session_id = create_session(data.username)

        return {
            "access_token": token,
            "session_id": session_id
        }

    except Exception as e:
        print("❌ LOGIN ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        cursor.close()
        conn.close()

# ================================
# ASK (PROTECTED)
# ================================
@app.post("/ask")
async def ask(data: QueryRequest, username: str = Depends(get_current_user)):

    try:
        answer = await asyncio.wait_for(
            run_rag(data.query, data.session_id),
            timeout=60
        )

        return {
            "answer": answer,
            "user": username
        }

    except asyncio.TimeoutError:
        return {"answer": "⚠️ Request timed out"}