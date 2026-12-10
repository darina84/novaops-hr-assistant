"""Ingest the whole NovaOps document set into ONE index, each chunk labelled.

Copied from the Lesson 7 lab (code/02-filtering/ingest.py). What changed for the
project:
  - DATA_DIR points at data/docs/, which holds all seven corpora: the lab's handbook
    and manager_playbook, plus contracts, employment, internal_memos, it_kb and
    policies from the homework (102 documents).
  - Chunking stays at 150 words with a 30-word overlap: the winner of my Lesson 6
    chunk-size study (see README.md).

Every document starts with a frontmatter header, e.g.:

    ---
    last_updated: 2025-03-07
    corpus: handbook
    audience: all
    ---

The header is parsed (authoritative) and each chunk is indexed with:
  - corpus + source + chunk -> the citation label "[corpus/file.md #n]".
  - audience     -> the access filter ('all' or 'manager'; offer letters are 'manager').
  - subjects     -> the LLM tags the document; powers the optional subject filter.
  - last_updated -> only the lab's 32 documents carry a date; the rest index None.

The frontmatter is metadata, not content, so it is stripped before chunking/embedding.

    python kb/create_index.py   # once, first
    python kb/ingest.py
"""
import time
from pathlib import Path

from opensearchpy import helpers

from client import INDEX_NAME, embed_passages, opensearch_client
from subjects import load_or_tag

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"

# My Lesson 6 winner (README.md, "Decisions").
CHUNK_WORDS = 150
OVERLAP_WORDS = 30

# Chunks per embedding call — batched for the same reason as Part 1: one call per
# chunk would be ~400 calls against a free tier of about 40 requests a minute.
EMBED_BATCH = 50


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split a '---'-fenced header from the body. Returns (meta, body). The header
    is flat 'key: value' lines — no YAML library needed. manager_playbook/coaching.md:

        "---\\nlast_updated: 2025-05-10\\ncorpus: manager_playbook\\naudience: manager\\n---\\n\\n# Coaching ..."
        -> ({"last_updated": "2025-05-10", "corpus": "manager_playbook", "audience": "manager"},
            "# Coaching ...")
    """
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)           # ['', '\nkey: val\n...', '\nbody...']
    if len(parts) < 3:
        return {}, text
    meta = {}
    for line in parts[1].strip().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")


def chunk_document(text: str) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
        start += CHUNK_WORDS - OVERLAP_WORDS
    return chunks


def load_documents_with_metadata() -> list[dict]:
    """Read every .md file and split its frontmatter METADATA from its body TEXT.
    Returns one dict per FILE (not per chunk) — build_records() chunks them later,
    after the subject tagger has seen each whole document."""
    documents = []
    for corpus_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        for path in sorted(corpus_dir.glob("*.md")):
            meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
            documents.append({
                "key": f"{corpus_dir.name}/{path.name}",       # unique id across corpora
                "corpus": meta.get("corpus", corpus_dir.name),
                "audience": meta.get("audience", "all"),        # access metadata
                "last_updated": meta.get("last_updated"),       # recency metadata
                "source": path.name,
                "text": body,                                   # body only — frontmatter stripped
            })
    return documents


def wait_until_indexed(client, expected: int, timeout: int = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if client.count(index=INDEX_NAME)["count"] >= expected:
                return
        except Exception:
            pass
        time.sleep(2)
    print("  (still finalizing — documents may take a few more seconds to appear)")


def build_records(documents: list[dict], tags: dict) -> list[dict]:
    """Chunk each document and attach its metadata — one record per chunk (no vector
    yet). This is the whole diff vs Part 1's ingest: the extra metadata fields."""
    records = []
    for doc in documents:
        for number, chunk in enumerate(chunk_document(doc["text"])):
            records.append({
                "text": chunk,
                "source": doc["source"],
                "corpus": doc["corpus"],
                "chunk": number,                       # 0, 1, 2… within the file: an answer cites "file #n"
                "audience": doc["audience"],           # role-forced access filter
                "subjects": tags[doc["key"]],          # LLM-smart planning-filter
                "last_updated": doc["last_updated"],   # user-flexible recency filter
            })
    return records


def embed_records(records: list[dict]) -> None:
    """Add an embedding vector to each record, in place — EMBED_BATCH chunks per call."""
    for start in range(0, len(records), EMBED_BATCH):
        batch = records[start:start + EMBED_BATCH]
        for rec, vector in zip(batch, embed_passages([rec["text"] for rec in batch])):
            rec["vector"] = vector
        print(f"  embedded {start + len(batch)}/{len(records)}")


def index_records(client, records: list[dict]) -> None:
    """Bulk-index the records, then wait until they're searchable. aoss auto-assigns
    document ids, so we do NOT set _id (Serverless rejects a caller-supplied id)."""
    actions = [{"_index": INDEX_NAME, "_source": rec} for rec in records]
    helpers.bulk(client, actions)
    wait_until_indexed(client, len(records))
    print(f"Indexed {len(records)} chunks (audience + subjects + last_updated) into '{INDEX_NAME}'.")


def main() -> None:
    # This main() IS the ingest pipeline — read it top to bottom, one stage per line.
    client = opensearch_client()                                  # open the OpenSearch client
    documents = load_documents_with_metadata()                    # read each .md; split frontmatter (audience/corpus/date) from the body
    print(f"Tagging {len(documents)} documents with subjects (cached after the first run)...")
    tags = load_or_tag({d["key"]: d["text"] for d in documents})  # the LLM labels each doc with subjects; cached to subjects.json
    records = build_records(documents, tags)                      # chunk every doc + attach its metadata -> one record per chunk
    print(f"Built {len(records)} chunks. Embedding + indexing...")
    embed_records(records)                                        # add an embedding vector to each chunk (in batches)
    index_records(client, records)                                # bulk-load into OpenSearch, then wait until searchable


if __name__ == "__main__":
    main()
