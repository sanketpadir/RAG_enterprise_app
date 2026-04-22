# ================================
# IMPORTS
# ================================
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder


# ================================
# LOAD EMBEDDING MODEL
# ================================
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en",
    encode_kwargs={"normalize_embeddings": True}
)


# ================================
# LOAD FAISS INDEX
# ================================
vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)


# ================================
# LOAD FAST RERANKER (IMPORTANT)
# ================================
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-4-v2")  # faster


# ================================
# RERANK FUNCTION (OPTIMIZED)
# ================================
def rerank_documents(query, docs, top_k=3):
    pairs = [(query, doc.page_content[:500]) for doc in docs]  # trim content

    scores = reranker.predict(pairs)

    scored_docs = list(zip(docs, scores))

    ranked_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)

    return [doc for doc, score in ranked_docs[:top_k]]


# ================================
# RETRIEVAL WITH RERANKING (FASTER)
# ================================
def retrieve_with_rerank(query):
    docs = vectorstore.similarity_search(query, k=15)
    if not docs:
        print(f"⚠️ No documents found for: {query}")
        return []
    ranked = rerank_documents(query, docs, top_k=5)
    print(f"✅ Retrieved {len(ranked)} reranked documents for: {query}")
    return ranked


# ================================
# FORMAT DOCS (TRIMMED)
# ================================
def format_docs(docs):
    if not docs:
        return "No relevant documents found."
    
    formatted = []
    for doc in docs:
        content = doc.page_content
        source = doc.metadata.get("title", "Unknown")
        page = doc.metadata.get("page", "N/A")

        formatted.append(f"Source: {source} (Page: {page})\n{content}")

    return "\n\n".join(formatted)


# ================================
# LOAD FAST LLM (IMPORTANT)
# ================================
llm = ChatOllama(
    model="mistral",   # faster than mistral
    temperature=0
)


# ================================
# PROMPT
# ================================
prompt = ChatPromptTemplate.from_template("""
You are a market research expert. Provide accurate, detailed answers based on the research data.

Context provided:
{context}

Question:
{question}

Instructions:
- Answer using ONLY information from the context above
- If the exact answer is not in the context, say: "Not available in the provided data"
- Always cite the source document

Answer:
""")


# ================================
# RAG CHAIN
# ================================
rag_chain = (
    {
        "context": lambda x: format_docs(retrieve_with_rerank(x)),
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ================================
# WARMUP & VALIDATION (IMPORTANT)
# ================================
print("🔄 Testing RAG system...")
test_response = rag_chain.invoke("test query")
if "Not available" in test_response:
    print("⚠️ WARNING: FAISS index may be empty or documents not retrieved correctly")
    print(f"Vector store has {vectorstore.index.ntotal} documents")


# ================================
# TEST QUERY
# ================================
query = "What is the CAGR of automotive mirror market?"

response = rag_chain.invoke(query)

print("\nAnswer:\n", response)


# ================================
# INTERACTIVE CHAT
# ================================
while True:
    query = input("\nAsk your question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    response = rag_chain.invoke(query)

    print("\nAnswer:\n", response)