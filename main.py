from app.rag import (
    load_pdf_chunks,
    build_index,
    retrieve_relevant_chunks,
    answer_with_rag
)

from app.lawyer_db import init_db, add_lawyer, search_lawyers
from app.draft import generate_legal_notice
from app.utils import ensure_dir


app = FastAPI(title="VakilSaab AI Agent")

UPLOAD_DIR = "uploads"
ensure_dir(UPLOAD_DIR)

init_db()


# -------------------- PDF Upload --------------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        filename: Optional[str] = file.filename

        if filename is None:
            return JSONResponse(status_code=400, content={"error": "Invalid upload: No filename found"})

        file_path = os.path.join(UPLOAD_DIR, filename)

        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        chunks = load_pdf_chunks(file_path)
        count = build_index(chunks)

        return {"status": "success", "chunks_indexed": count}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# -------------------- RAG Query --------------------

@app.post("/qa")
async def qa(question: str = Form(...)):
    try:
        all_chunks = []

        for pdf in os.listdir(UPLOAD_DIR):
            pdf_path = os.path.join(UPLOAD_DIR, pdf)

            if os.path.isfile(pdf_path) and pdf.lower().endswith(".pdf"):
                chunks = load_pdf_chunks(pdf_path)
                all_chunks.extend(chunks)

        if not all_chunks:
            return {"answer": "No valid PDFs found. Upload a text-based PDF first."}

        context_chunks = retrieve_relevant_chunks(question, all_chunks)
        answer = answer_with_rag(question, context_chunks)

        return {"answer": answer}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# -------------------- Add Lawyer --------------------

@app.post("/add-lawyer")
async def add_lawyer_endpoint(
    name: str = Form(...),
    city: Optional[str] = Form(None),
    expertise: Optional[str] = Form(None),
    rating: float = Form(...)
):
    try:
        if city is None or expertise is None:
            return JSONResponse(status_code=400, content={"error": "City and expertise cannot be empty"})

        add_lawyer(name, city, expertise, rating)
        return {"status": "added"}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# -------------------- Search Lawyers --------------------

@app.get("/search-lawyers")
async def search_lawyer_endpoint(
    city: Optional[str] = None,
    expertise: Optional[str] = None,
    min_rating: float = 0.0
):
    try:
        result = search_lawyers(city, expertise, min_rating)
        return {"results": result}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# -------------------- Legal Draft --------------------

@app.post("/draft")
async def draft_endpoint(
    client: str = Form(...),
    opponent: str = Form(...),
    issue: str = Form(...),
    goal: str = Form(...)
):
    try:
        text = generate_legal_notice(client, opponent, issue, goal)
        return {"notice": text}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
