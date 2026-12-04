"""Read PDFs, split them into chunks, embed them and store them in Chroma.

    python ingest.py data/notes            # a folder or a single PDF

Stop the API first: two programs should not write to the database at once.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pypdf import PdfReader

import config

# A page with fewer characters than this is treated as having no real text.
MIN_PAGE_CHARS = 20
BATCH_SIZE = 256


class IngestError(Exception):
    """A problem with the file that the user can understand and fix."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    file_name: str
    page: int  # position in the PDF file, starting at 1
    doc_id: str
    index: int


# ---------- extraction ----------

def clean_page_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    # Characters that cannot be saved as UTF-8 would crash the database.
    text = text.encode("utf-8", "ignore").decode("utf-8")
    # Join words that a line break split with a hyphen: "embed-\nding".
    text = re.sub(r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(data: bytes) -> tuple[list[tuple[int, str]], list[int]]:
    """Return [(page_number, text)] and the page numbers that had no usable text."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("This PDF is password protected.")
        total = len(reader.pages)
    except IngestError:
        raise
    except Exception as error:  # pypdf raises many types for damaged files
        raise IngestError(f"Could not read this PDF ({type(error).__name__}).") from error

    pages, empty = [], []
    for number in range(1, total + 1):
        try:
            text = clean_page_text(reader.pages[number - 1].extract_text())
        except Exception:  # one bad page should not lose the whole file
            text = ""
        if len(text) >= MIN_PAGE_CHARS:
            pages.append((number, text))
        else:
            empty.append(number)
    if not pages:
        raise IngestError("No text found. This looks like a scanned or handwritten PDF, "
                          "which needs OCR and is not supported yet.")
    return pages, empty


# ---------- chunking ----------

def chunk_text(text: str, count_tokens: Callable[[list[str]], list[int]],
               chunk_size: int, overlap: int) -> list[str]:
    """Split on spaces into chunks of at most chunk_size tokens.

    Neighbouring chunks share up to `overlap` tokens.
    """
    words: list[str] = []
    counts: list[int] = []
    original = text.split()
    if not original:
        return []
    for word, count in zip(original, count_tokens(original)):
        if count <= chunk_size:
            words.append(word)
            counts.append(count)
        else:  # a very long string, such as a URL: cut it into pieces
            step = max(1, chunk_size // 2)
            pieces = [word[i:i + step] for i in range(0, len(word), step)]
            words.extend(pieces)
            counts.extend(count_tokens(pieces))

    chunks, start = [], 0
    while start < len(words):
        end, used = start, 0
        while end < len(words) and (end == start or used + counts[end] <= chunk_size):
            used += counts[end]
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        next_start, shared = end, 0
        while next_start - 1 > start and shared + counts[next_start - 1] <= overlap:
            next_start -= 1
            shared += counts[next_start]
        start = next_start
    return chunks


def file_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def build_chunks(data: bytes, file_name: str, count_tokens, chunk_size: int, overlap: int):
    pages, empty = extract_pages(data)
    doc_id = file_id(data)
    chunks: list[Chunk] = []
    for page, text in pages:
        for index, piece in enumerate(chunk_text(text, count_tokens, chunk_size, overlap)):
            chunks.append(Chunk(f"{doc_id}:{page}:{index}", piece, file_name, page, doc_id, index))
    return chunks, len(pages), empty


# ---------- embeddings and storage ----------

class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        # Imported here so that tests can run without the large libraries.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def count_tokens(self, words: list[str]) -> list[int]:
        encoded = self.model.tokenizer(words, add_special_tokens=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def open_collection(settings: config.Settings, path: Path | None = None, reset: bool = False):
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    path = Path(path or config.CHROMA_DIR)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
    # One collection per chunking setting, so different chunk sizes never mix.
    name = f"notes_{settings.chunk_size}_{settings.overlap}"
    if reset and name in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(name)
    # embedding_function=None: we always pass our own embeddings.
    return client.get_or_create_collection(
        name=name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)


def ingest_pdf(data: bytes, file_name: str, collection, embedder, settings: config.Settings) -> dict:
    """Add one PDF. Same content is skipped; a new version of a file replaces the old."""
    file_name = Path(file_name.replace("\\", "/")).name
    doc_id = file_id(data)
    existing = collection.get(where={"file_name": file_name}, include=["metadatas"])
    same_content = collection.get(where={"doc_id": doc_id}, include=["metadatas"])

    if same_content["ids"]:
        stored_name = same_content["metadatas"][0]["file_name"]
        return {"file_name": stored_name, "status": "already_indexed",
                "chunks": len(same_content["ids"]), "pages_without_text": []}

    chunks, page_count, empty = build_chunks(
        data, file_name, embedder.count_tokens, settings.chunk_size, settings.overlap)

    # Embed everything first, so a failure here leaves the old version untouched.
    embeddings: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        embeddings.extend(embedder.embed([c.text for c in chunks[start:start + BATCH_SIZE]]))

    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            collection.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embeddings[start:start + BATCH_SIZE],
                metadatas=[{"file_name": c.file_name, "page": c.page, "doc_id": c.doc_id,
                            "chunk_index": c.index} for c in batch])
    except Exception:
        # Do not leave half a file behind: it would later look "already indexed".
        stored = collection.get(where={"doc_id": doc_id}, include=["metadatas"])["ids"]
        if stored:
            collection.delete(ids=stored)
        raise
    # Remove the old version only after the new one is stored.
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    return {"file_name": file_name, "status": "replaced" if existing["ids"] else "added",
            "chunks": len(chunks), "pages_with_text": page_count, "pages_without_text": empty}


def list_documents(collection) -> list[dict]:
    documents: dict[str, dict] = {}
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        entry = documents.setdefault(meta["file_name"],
                                     {"file_name": meta["file_name"], "chunks": 0, "pages": set()})
        entry["chunks"] += 1
        entry["pages"].add(meta["page"])
    return [{**d, "pages": len(d["pages"])} for d in sorted(documents.values(), key=lambda d: d["file_name"])]


def delete_document(collection, file_name: str) -> int:
    ids = collection.get(where={"file_name": file_name}, include=["metadatas"])["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def find_pdfs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    found = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    names = [p.name for p in found]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise IngestError(f"Files in different folders share a name: {repeated}. Rename them.")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    pdfs = find_pdfs(args.path)
    if not pdfs:
        raise SystemExit(f"No PDF files found at {args.path}")
    settings = config.load_settings()
    embedder = Embedder()
    collection = open_collection(settings)
    for pdf in pdfs:
        try:
            result = ingest_pdf(pdf.read_bytes(), pdf.name, collection, embedder, settings)
        except IngestError as error:
            print(f"FAILED  {pdf.name}: {error}")
            continue
        print(f"{result['status']:16} {result['file_name']} ({result['chunks']} chunks)")
        if result["pages_without_text"]:
            print(f"                 pages with no text (not searchable): {result['pages_without_text']}")


if __name__ == "__main__":
    main()
