"""Find the chunks most similar to a question.

    python retriever.py "what is a binary search tree"
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import config


@dataclass(frozen=True)
class Hit:
    text: str
    file_name: str
    page: int
    score: float  # cosine similarity: higher means more similar


def retrieve(question: str, collection, embedder, top_k: int) -> list[Hit]:
    total = collection.count()
    if total == 0 or not question.strip():
        return []
    result = collection.query(
        query_embeddings=embedder.embed([question]),
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"])
    hits = [
        # With cosine space, Chroma returns distance = 1 - similarity.
        Hit(text, meta["file_name"], int(meta["page"]), 1.0 - float(distance))
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]
    return sorted(hits, key=lambda h: h.score, reverse=True)


def main() -> None:
    from ingest import Embedder, open_collection

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    args = parser.parse_args()
    settings = config.load_settings()
    hits = retrieve(args.question, open_collection(settings), Embedder(), settings.top_k)
    if not hits:
        print("The index is empty. Run: python ingest.py data/notes")
    for rank, hit in enumerate(hits, start=1):
        print(f"\n{rank}. {hit.file_name}, page {hit.page} (score {hit.score:.3f})\n{hit.text[:400]}")


if __name__ == "__main__":
    main()
