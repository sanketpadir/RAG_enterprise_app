from langchain_text_splitters import RecursiveCharacterTextSplitter
from sql_metadata import enriched_docs

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_docs = splitter.split_documents(enriched_docs)
print(f"✅ Split {len(enriched_docs)} documents into {len(split_docs)} chunks")   