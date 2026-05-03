from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embedding model
embedding = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Vector DB
db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding
)

# Text splitter (chunking)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# -------- STORE TEXT (WITH CHUNKING) --------
def store_text(text: str):
    chunks = splitter.split_text(text)
    db.add_texts(chunks)
    db.persist()


# -------- SEARCH --------
def search(query: str, k: int = 3):
    results = db.similarity_search(query, k=k)
    return [doc.page_content for doc in results]