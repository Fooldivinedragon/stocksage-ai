"""Build the RAG search index from news headlines and company documents (PDFs).

Company documents go in data/documents/<COMPANY_ID>/  e.g. data/documents/INFY/q2-fy27-press-release.pdf
(quarterly results press releases, annual reports, investor presentations from the company's
investor-relations page or NSE). They are split into overlapping chunks of ~220 words.

CLI: .venv\\Scripts\\python.exe -m src.rag.ingestion
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.helpers import load_config, project_path

INDEX_DIR = project_path("data/index")
DOCS_DIR = project_path("data/documents")
CHUNK_WORDS, OVERLAP = 220, 40


def news_documents(conn) -> list[dict]:
    df = pd.read_sql(
        """SELECT a.article_id, a.title, a.source, a.url, a.published_at, a.market_date, a.company_id,
                  c.company_name, s.predicted_label, e.event_type
           FROM articles a JOIN companies c ON c.company_id = a.company_id
           LEFT JOIN sentiment s ON s.article_id = a.article_id
           LEFT JOIN events e ON e.article_id = a.article_id
           WHERE a.is_noise = 0 AND a.duplicate_of IS NULL""", conn)
    return [{"doc_id": f"news:{r.article_id}", "kind": "news", "company_id": r.company_id,
             "company": r.company_name, "title": r.title, "text": r.title, "source": r.source or "",
             "url": r.url or "", "date": (r.published_at or "")[:10], "sentiment": r.predicted_label or "",
             "event": r.event_type or ""} for r in df.itertuples()]


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def pdf_documents(docs_dir: Path = DOCS_DIR) -> list[dict]:
    from pypdf import PdfReader

    names = {c["id"]: c["name"] for c in load_config()["companies"]}
    out = []
    for pdf in sorted(docs_dir.glob("*/*.pdf")):
        cid = pdf.parent.name.upper()
        try:
            reader = PdfReader(str(pdf))
        except Exception as ex:  # noqa: BLE001
            print(f"  ! cannot read {pdf.name}: {ex}")
            continue
        for page_no, page in enumerate(reader.pages, 1):
            text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
            for j, chunk in enumerate(chunk_words(text)):
                out.append({"doc_id": f"pdf:{cid}:{pdf.stem}:{page_no}:{j}", "kind": "document",
                            "company_id": cid, "company": names.get(cid, cid),
                            "title": f"{pdf.stem} (page {page_no})", "text": chunk, "source": pdf.name,
                            "url": "", "date": "", "sentiment": "", "event": ""})
    return out


def build_index(conn, log=print) -> dict:
    import faiss

    from src.nlp.embeddings import Embedder

    docs = news_documents(conn) + pdf_documents()
    n_pdf = sum(d["kind"] == "document" for d in docs)
    log(f"  indexing {len(docs) - n_pdf} headlines and {n_pdf} document chunks")
    emb = Embedder().encode([d["text"] for d in docs]).astype(np.float32)
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product on normalised vectors = cosine
    index.add(emb)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "docs.json").write_text(json.dumps(docs), encoding="utf-8")
    return {"headlines": len(docs) - n_pdf, "document_chunks": n_pdf}


if __name__ == "__main__":
    from src.database.models import get_connection, init_db

    conn = get_connection()
    init_db(conn)
    print(build_index(conn))
