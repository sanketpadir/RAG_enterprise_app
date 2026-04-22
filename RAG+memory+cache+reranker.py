# ================================
# IMPORTS
# ================================
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_core.messages import HumanMessage, AIMessage

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder


# ================================
# MEMORY + CACHE
# ================================
chat_history = []
cache = {}   # 🔥 simple in-memory cache


# ================================
# LOAD EMBEDDINGS + FAISS
# ================================
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en",
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)


# ================================
# RERANKER (FAST)
# ================================
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-4-v2")


def rerank_documents(query, docs, top_k=7):
    if not docs:
        return []
    pairs = [(query, doc.page_content[:800]) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    result = [doc for doc, _ in ranked[:top_k]]
    
    return result


def retrieve_with_rerank(query):
    docs = vectorstore.similarity_search(query, k=25)
    if not docs:
        print(f"⚠️ No documents found for: {query}")
        return []
    ranked = rerank_documents(query, docs, top_k=7)
    print(f"📌 Retrieved {len(ranked)} top documents")
    return ranked


# ================================
# FORMAT DOCS
# ================================
def format_docs(docs):
    if not docs:
        return "[NO DOCUMENTS RETRIEVED]"
    
    formatted = []
    for i, doc in enumerate(docs, 1):
        title = doc.metadata.get('title', 'Unknown')
        page = doc.metadata.get('page', 'N/A')
        # Significantly increased to 2000 chars to preserve full context
        content = doc.page_content[:2000]
        formatted.append(f"[DOC {i}] Source: {title} | Page: {page}\n{content}")
    
    result = "\n\n".join(formatted)
    print(f"📄 Formatted {len(docs)} documents, total length: {len(result)} chars")
    return result


# ================================
# FORMAT CHAT HISTORY
# ================================
def format_chat_history():
    history_text = ""
    for msg in chat_history[-6:]:  # limit memory
        if isinstance(msg, HumanMessage):
            history_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"Assistant: {msg.content}\n"
    return history_text


# ================================
# LLM
# ================================
llm = ChatOllama(
    model="mistral",
    temperature=0
)


# ================================
# PROMPT
# ================================
prompt = ChatPromptTemplate.from_template("""
You are a market research expert. Your ONLY job is to answer based on the provided documents.

*** CRITICAL INSTRUCTIONS ***
1. ONLY use information from the documents below
2. DO NOT add information from your training data
3. If the answer is in the documents, extract and provide it with specific numbers/data
4. ALWAYS cite which document [DOC X] the information comes from
5. If the information is genuinely NOT in any of the documents, then say: "This information is not available in the provided documents."

Chat History (previous context):
{history}

=== RETRIEVED DOCUMENTS ===
{context}
=== END DOCUMENTS ===

User's Question:
{question}

Your Answer (cite sources like [DOC 1], [DOC 2], etc.):
""")


# ================================
# RAG CHAIN
# ================================
rag_chain = (
    {
        "context": lambda x: format_docs(retrieve_with_rerank(x)),
        "question": RunnablePassthrough(),
        "history": lambda x: format_chat_history()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ================================
# CHAT FUNCTION (WITH CACHE)
# ================================
def ask_question(query):

    # 🔥 STEP 1: Check cache
    if query in cache:
        print("\n⚡ Cache hit")
        return cache[query]

    print(f"\n🔍 Searching for: {query}")
    
    # 🔥 STEP 2: Run RAG
    response = rag_chain.invoke(query)

    # 🔥 STEP 3: Store in cache
    cache[query] = response

    return response


# ================================
# CHAT LOOP
# ================================
print(f"\n✅ RAG System Ready")
print(f"📊 Total documents in index: {vectorstore.index.ntotal}")
print(f"💡 Type 'exit' to quit\n")

while True:
    query = input("\n❓ Ask: ")

    if query.lower() == "exit":
        print("\n👋 Goodbye!")
        break

    response = ask_question(query)

    print(f"\n✍️ Answer: {response}")

    # Save memory
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response))