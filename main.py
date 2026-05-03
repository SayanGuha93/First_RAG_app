import logging
from fastapi import FastAPI, UploadFile, File
import inngest
import inngest.fast_api
from dotenv import load_dotenv
from pypdf import PdfReader
from vector_db import store_text
from llm import generate_answer


from vector_db import store_text, search

load_dotenv()

# ------------------ Inngest Client ------------------
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

# ------------------ Inngest Function ------------------
@inngest_client.create_function(
    fn_id="RAG: Ingest Text",
    trigger=inngest.TriggerEvent(event="rag/ingest_text")
)
async def rag_ingest_text(ctx: inngest.Context):
    
    data = ctx.event.data
    text = data.get("text")

    if not text:
        return {"error": "No text provided"}

    # Store in vector DB
    store_text([text])

    return {"status": "stored successfully"}


# ------------------ FastAPI App ------------------
app = FastAPI()


# ------------------ Search API ------------------
@app.get("/search")
def search_api(q: str):
    results = search(q)
    return {"results": results}


# ------------------ Upload API (optional) ------------------
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8")

    store_text([text])

    return {"status": "file stored"}

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    
    contents = await file.read()

    # Save temporarily
    with open("temp.pdf", "wb") as f:
        f.write(contents)

    # Read PDF
    reader = PdfReader("temp.pdf")

    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() or ""

    # Store (with chunking + embeddings)
    store_text(full_text)

    return {"status": "PDF processed and stored"}

@app.get("/ask")
def ask_question(q: str):
    # 1. Retrieve relevant chunks
    chunks = search(q)

    if not chunks:
        return {"answer": "No relevant data found."}

    # 2. Generate answer using LLM
    answer = generate_answer(q, chunks)

    return {
        "question": q,
        "answer": answer,
        "sources": chunks
    }

# ------------------ Inngest Serve ------------------
inngest.fast_api.serve(
    app,
    inngest_client,
    functions=[rag_ingest_text]
)