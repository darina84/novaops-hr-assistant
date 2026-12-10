# NovaOps HR Assistant

The final project of the AI Engineering course: the **HR-Onboarding assistant** for
NovaOps. It answers employees' and managers' questions from NovaOps' records and documents,
showing only what the caller is allowed to read, and cites the chunk behind every claim.

This repository grows lesson by lesson:

| Lesson | Piece | Status |
|---|---|---|
| 7 | `search_knowledge_base`: the retrieval tool over the whole document set | ✅ built |
| 7 | The tool in Lesson 4's onboarding agent (`agent/onboarding_agent.py`) | ✅ built |
| 7 | Evaluation harness (`eval_harness.py`) | ✅ built |
| 7 | Evaluation runs: candidates on the project's 16, then the lab's 17 | next |
| 8 | MCP server that serves the tools | — |
| 10 | The HR agent wired to the tools | — |

## Decisions

### Vector store: Amazon OpenSearch Serverless

I use **OpenSearch**, the store the Lesson 7 lab runs on. My collection is already set up
and working (credentials in the shared `.env`, collection `OPENSEARCH_COLLECTION`).

Why OpenSearch and not FAISS:

- **The access filter runs inside the search.** Every chunk carries an `audience` label
  (`all` or `manager`), and the filter sits *inside* the k-NN query, so the engine applies
  it while walking the HNSW graph. An employee's search never visits a manager-only chunk
  (the playbook, the offer letters). With FAISS I would need one index per audience, or
  have to drop forbidden chunks after the search; that is more code to get right, and
  forgetting it once leaks data.
- **One index, many filters.** The subject filter (`terms` on `subjects`) and the recency
  filter (`range` on `last_updated`) are just more clauses on the same index. Adding a
  document kind (contracts, IT articles, memos) is a re-ingest, not a new index.
- **A managed store that the next lessons reuse.** Lesson 8's MCP server and Lesson 10's
  agent call the same store. It scales to zero when idle, so it costs pennies.
- **The lab's code runs as it is.** The tool is assembled from the lab's tested modules
  rather than reimplemented.

The project uses its own index, `novaops-hr-kb-<embedding provider>`, in the same
collection, so the lab's `novaops-kb-*` index stays untouched.

### Chunking: 150 words, 30-word overlap

In my Lesson 6 chunk-size study, **150/30** was the winner, so the project keeps it
instead of the lab's 250/50 default. Small chunks suit this document set: most of the
new documents (offer letters, IT articles, memos) are short, with one fact per line or
section, and a 150-word chunk keeps a fact together with its heading without pulling in
unrelated sections. That gives the reranker sharper candidates to score. The 30-word
overlap keeps a sentence that crosses a chunk boundary whole in at least one chunk.

Set in [kb/ingest.py](kb/ingest.py) (`CHUNK_WORDS`, `OVERLAP_WORDS`). Changing it means a
full re-ingest.

### Subjects: extended to 13 and all documents re-tagged

The lab's 9 subjects were written for the handbook and the playbook. The new document
kinds needed homes, and the lab's catch-all `devices_security_and_systems` was split:

- `devices_and_equipment`, `system_access_and_accounts` and `security_and_compliance`
  replace `devices_security_and_systems`.
- `vendor_contracts_and_procurement` is new, for contracts, SLAs, renewals and seat limits.
- `employee_records` is new, for a named person's offer letter, summary, statement of work
  or approval profile.

Because the split changes where some of the lab's documents belong, all 102 documents were
re-tagged (one model call each, cached in [kb/subjects.json](kb/subjects.json)).

### Retrieval defaults

These are the lab's Part 4 winner, all settings in `kb/search.py` (`Settings`):

- **Subject filter off** by default (`use_subjects=False`). Part 4 found it added a call and
  no completeness. It stays as a switch, because the evaluation on this bigger document set
  decides whether it is worth turning on.
- **10 candidates per query**, merged without duplicates, **reranked** in one call against
  the user's original question.
- **Cut: every chunk scoring ≥ 0.6** (at least one), or a fixed top k (`cut="top_k"`).

## How `search_knowledge_base` works

```python
from search import search_knowledge_base

chunks = search_knowledge_base(
    question="What equipment does Maya Cohen's offer letter include?",  # the user's message
    queries=["Maya Cohen offer letter equipment"],                     # written by the agent
    caller_id="E018",                                                  # the signed-in user
)
# -> [{"label": "employment/maya_cohen_offer_letter.md #0", "text": "...", "score": 0.95, ...}, ...]
```

1. **Who is asking:** `audience_for(caller_id)` reads `data/people.json`. Anyone who has a
   direct report is a `manager`; everyone else, including unknown ids, is an `employee`.
2. **Plan** (optional): `plan_subjects(question)` picks one or two subjects. An empty plan
   means no filter.
3. **Search:** one filtered k-NN per query, with the access filter always inside it.
4. **Merge:** each chunk once, keyed by its label.
5. **Rerank:** `rerank_all(question, pool)` scores the whole pool in one call.
6. **Cut:** ≥ 0.6 (at least one), or top k.

It returns the kept chunks, best first, each with its `[corpus/file #n]` label, text and
score. There is no answer inside: the agent answers and cites the labels.
`question` and `caller_id` are set by code, never by the model: a caller the model could
name is a caller anyone could claim to be.

## The agent

[agent/onboarding_agent.py](agent/onboarding_agent.py) is Lesson 4's onboarding agent
with `search_knowledge_base` added beside the four records tools. The tool's definition
has one argument, `queries` (Lesson 6's split search). Its registry entry is built for
each user message and fills in `question` (the user's message) and `caller_id` (the
signed-in user) itself. Anything else the model sends is dropped. The system prompt
asks for the chunk label after each claim, and `check_citations` checks the answer.

**Search budget:** the agent gets 3 knowledge-base searches per message. Search always
returns its best matches, so an employee asking a playbook-only question got close-but-wrong
handbook chunks and kept rewording the search until the turn cap (8 searches, no answer,
with or without a prompt rule). The limit in code ends that, and the agent then says it
couldn't find the answer.

## Layout

```
00-common/        model plumbing from the lab (llm.py, embeddings.py, providers.py)
data/docs/        the 102 documents, one folder per corpus:
                  handbook, manager_playbook (lab) + contracts, employment,
                  internal_memos, it_kb, policies (homework)
data/people.json  employees and managers: who may read what
data/*.jsonl      question sets: project_questions (16), eval_questions (17), graph_questions (8)
kb/client.py      OpenSearch + embeddings (lab, own index name)
kb/create_index.py, ingest.py, subjects.py, people.py, planner.py, retrieval.py  (Lesson 7 Part 2)
kb/reranker.py    (Lesson 7 Part 3)
kb/search.py      search_knowledge_base: the retrieval tool
records/          Lesson 4's NovaOps database (db.py + SQL): the records tools
agent/onboarding_agent.py  Lesson 4's agent + search_knowledge_base as a tool
kb/judges.py      the lab's LLM judges (Lesson 7 Part 2)
eval_harness.py   scores search_knowledge_base on the question sets
runs/             each evaluation run, saved as JSON
```

## Setup and run

The `.env` is shared with the lessons, in the folder above this repo
(`/Users/constantine/ai-lessons/.env`), and is found automatically. It needs the NVIDIA
and Gemini keys and the `OPENSEARCH_*` settings.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python kb/create_index.py   # once: the index with its label fields
python kb/ingest.py         # tag (cached) -> chunk 150/30 -> embed -> index
python kb/search.py         # demo: an employee and a manager ask about an offer letter
python agent/onboarding_agent.py              # the agent: a playbook-only question as E001, then E018
python agent/onboarding_agent.py E018 "..."  # your own question, as any caller

python eval_harness.py --list                                   # configs and question sets
python eval_harness.py --set project --configs rerank_t06,rerank_top3  # prints the call count, waits for 'go'
```
