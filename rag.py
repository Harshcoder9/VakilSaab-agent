# rag.py
import os
import fitz
import numpy as np
import faiss
from dotenv import load_dotenv

# new sdk
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

INDEX_PATH = "faiss.index"
EMBED_MODEL = "models/text-embedding-004"


# ----------------------- SAFE EMBEDDING -----------------------

def embed_text(text: str) -> np.ndarray:
    """Return a clean numpy float32 embedding"""
    if not isinstance(text, str):
        text = str(text)

    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text
    )

    # defensive checks to avoid None errors
    if not resp or not resp.embeddings:
        raise ValueError("Embedding API returned empty response.")

    values = resp.embeddings[0].values

    if not values:
        raise ValueError("Embedding returned no vector data.")

    return np.array(values, dtype="float32")


# ----------------------- PDF LOADING --------------------------

def load_pdf_chunks(file_path: str):
    doc = fitz.open(file_path)

    text = ""
    for page in doc:
        content = page.get_text()
        if content:
            text += str(content) + "\n"

    # manual chunking (NO langchain)
    chunks = []
    words = text.split()

    CHUNK_SIZE = 180
    step = 150

    for i in range(0, len(words), step):
        chunk_words = words[i:i + CHUNK_SIZE]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)

    return chunks


# ----------------------- BUILD INDEX --------------------------

def build_index(chunks):
    embeddings = []

    for c in chunks:
        emb = embed_text(c)

        # validate embedding
        if emb is None or not isinstance(emb, np.ndarray):
            raise ValueError("Embedding is None or wrong type.")

        if emb.ndim != 1:
            raise ValueError("Embedding is not 1D vector.")

        embeddings.append(emb)

    # Convert to 2D float32 FAISS matrix
    vectors = np.vstack(embeddings).astype("float32")

    # validate shape (n_samples, dim)
    if vectors.ndim != 2:
        raise ValueError("FAISS vectors matrix must be 2D.")

    n, dim = vectors.shape

    print(f"[DEBUG] Building FAISS index with shape: {vectors.shape}")

    # Create or load FAISS index
    if os.path.exists(INDEX_PATH):
        index = faiss.read_index(INDEX_PATH)

        # validate existing index dimension
        if index.d != dim:
            raise ValueError(f"Dimension mismatch: index dim={index.d}, new dim={dim}")

        index.add(vectors)  # <-- THIS IS WHERE ERROR USED TO OCCUR
    else:
        # Correct FAISS constructor requires dimension
        index = faiss.IndexFlatL2(dim)
        index.add(vectors) # type: ignore

    faiss.write_index(index, INDEX_PATH)

    return n



# ----------------------- RETRIEVE -----------------------------

def retrieve_chunks(query, all_chunks, k=5):
    if not os.path.exists(INDEX_PATH):
        return []

    index = faiss.read_index(INDEX_PATH)

    q_vec = embed_text(query).reshape(1, -1)

    distances, indexes = index.search(q_vec, k)

    result_chunks = []
    for i in indexes[0]:
        if 0 <= i < len(all_chunks):
            result_chunks.append(all_chunks[i])

    return result_chunks


# ----------------------- RAG ANSWER ---------------------------

def answer_with_rag(question: str, context_chunks: list[str]):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a legal assistant.

Use ONLY the context below to answer.
If the answer is not present, say "Not found".

Context:
{context}

Question: {question}
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return response.text

# --- TEMPORARY TEST RUNNER ---
if __name__ == "__main__":
    print("Testing RAG pipeline...\n")

    pdf_path = "Research Paper sem V.pdf"  # put a sample PDF in same folder
    print("Loading chunks...")
    chunks = load_pdf_chunks(pdf_path)
    print("Chunks loaded:", len(chunks))

    print("Building FAISS index...")
    count = build_index(chunks)
    print("Indexed chunks:", count)

    print("Retrieving...")
    relevant = retrieve_chunks("What is this case about?", chunks)
    print("Context returned:", relevant[:2])  # show first 2 chunks

    print("Generating answer...")
    ans = answer_with_rag("What is this case about?", relevant)
    print("\nRAG Answer:\n", ans)

