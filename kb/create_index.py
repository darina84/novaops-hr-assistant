"""Create the index — now with metadata fields for filtering.

Same HNSW vector field as Part 1, but the mapping gains three metadata fields, one
per KIND of filter this part teaches:
  - audience: 'all' or 'manager' — the ROLE-forced access filter (keyword).
  - subjects: the LLM-assigned topic labels — the LLM-smart planning-filter
    (keyword; a keyword field transparently holds an ARRAY, so a chunk can carry
    several subjects).
  - last_updated: the document's date — the USER-flexible recency filter (date).

Keyword fields are exact-match (fast term/terms filters); the date field supports
range filters.

    python kb/create_index.py
"""
import sys

from client import INDEX_NAME, embedding_dimension, opensearch_client


def index_body(dimension: int) -> dict:
    """Part 1's mapping plus the three metadata fields. `dimension` is the
    embedding model's vector width, measured by embedding_dimension()."""
    return {
        "settings": {"index": {"knn": True}},
        "mappings": {
            "properties": {
                "vector": {
                    "type": "knn_vector",
                    "dimension": dimension,
                    # innerproduct on unit-normalized vectors == cosine ranking (same
                    # as Lesson 6's IndexFlatIP). NextGen picks/GPU-accelerates the
                    # engine itself (stored as faiss), so we don't set an "engine" field.
                    "method": {"name": "hnsw", "space_type": "innerproduct"},
                },
                "text": {"type": "text"},
                "source": {"type": "keyword"},
                "corpus": {"type": "keyword"},
                "chunk": {"type": "integer"},                             # its number in its file: what a citation names
                "audience": {"type": "keyword"},                          # role-forced access filter
                "subjects": {"type": "keyword"},                          # LLM-smart subject filter
                "last_updated": {"type": "date", "format": "yyyy-MM-dd"}, # user-flexible recency filter
            }
        },
    }


def main() -> None:
    client = opensearch_client()
    if client.indices.exists(index=INDEX_NAME):
        count = client.count(index=INDEX_NAME)["count"]
        print(f"⚠  Index '{INDEX_NAME}' already exists ({count} docs indexed).")
        print("   Continuing DELETES it and recreates it with the metadata fields.")
        # Prompt only when a human is at the keyboard; piped/automated runs proceed.
        if sys.stdin.isatty():
            try:
                input("   Press Enter to proceed, or Ctrl+C to cancel... ")
            except KeyboardInterrupt:
                print("\n   Cancelled — index left untouched.")
                raise SystemExit(0)
        client.indices.delete(index=INDEX_NAME)
        print(f"   Deleted '{INDEX_NAME}'.")
    client.indices.create(index=INDEX_NAME, body=index_body(embedding_dimension()))
    print(f"Created index '{INDEX_NAME}' (HNSW + audience + subjects).")
    print("Next:  python kb/ingest.py")


if __name__ == "__main__":
    main()
