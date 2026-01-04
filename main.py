# =========================
# FIX FOR KERAS / TENSORFLOW ERROR
# =========================
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"   # Force PyTorch backend

# =========================
# IMPORTS
# =========================
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

import fitz  # PyMuPDF
import re
import json
import faiss
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


# =========================
# CONFIGURATION
# =========================
PDF_PATH = "./input.pdf"                 # Your PDF file
FAISS_INDEX_PATH = "rag_index.index"
METADATA_PATH = "rag_metadata.json"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# =========================
# STEP 1: EXTRACT TEXT FROM PDF
# =========================
def extract_pdf_text(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({
                "page": page_num + 1,
                "text": text
            })
    return pages

# =========================
# STEP 2: CLEAN TEXT
# =========================
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# =========================
# STEP 3: CHUNK TEXT
# =========================
def chunk_text(text, chunk_size=512, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

# =========================
# STEP 4: LOAD & CHUNK PDF
# =========================
print("📄 Extracting PDF text...")
pages = extract_pdf_text(PDF_PATH)

documents = []
chunk_id = 0

print("✂️ Chunking text...")
for page in pages:
    cleaned = clean_text(page["text"])
    chunks = chunk_text(cleaned, CHUNK_SIZE, CHUNK_OVERLAP)

    for chunk in chunks:
        documents.append({
            "chunk_id": chunk_id,
            "text": chunk,
            "source": "Comprehensive Guide for First Aid & CPR",
            "page": page["page"]
        })
        chunk_id += 1

print(f"✅ Total chunks created: {len(documents)}")

# =========================
# STEP 5: GENERATE EMBEDDINGS
# =========================
print("🧠 Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

texts = [doc["text"] for doc in documents]

print("🔢 Generating embeddings...")
embeddings = embedder.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True
)

# =========================
# STEP 6: STORE IN FAISS
# =========================
print("🗂️ Creating FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

faiss.write_index(index, FAISS_INDEX_PATH)
print(f"✅ FAISS index saved to {FAISS_INDEX_PATH}")

# =========================
# STEP 7: SAVE METADATA
# =========================
with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(documents, f, indent=2, ensure_ascii=False)

print(f"✅ Metadata saved to {METADATA_PATH}")

print("\n🎉 PDF SUCCESSFULLY UPLOADED INTO RAG")
