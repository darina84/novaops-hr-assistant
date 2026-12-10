"""OpenSearch client + embeddings for the knowledge base.

Copied from the Lesson 7 lab (code/02-filtering/client.py). The one change is the
index name: the project gets its own index, so the lab's index stays as it was.

The embedding model is chosen in .env (LLM_EMBEDDINGS) and reached through
call_embedding (00-common/embeddings.py), which retries a busy service;
providers.py holds the per-provider settings. The store is Amazon OpenSearch
Serverless, reached with your AWS credentials.
"""
import os

import boto3
from dotenv import find_dotenv, load_dotenv
from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection

from embeddings import call_embedding
from providers import EMBEDDINGS

load_dotenv(find_dotenv())

REGION = os.environ.get("AWS_REGION", "us-east-1")
# One index PER EMBEDDING PROVIDER: novaops-hr-kb-nvidia, novaops-hr-kb-gemini, ...
# Vectors from two embedding models live in different spaces (and even have
# different widths), so an index can only be searched with the model that built
# it. Naming it after LLM_EMBEDDINGS means switching provider points at a fresh
# index instead of querying old vectors with a new model.
INDEX_NAME = f"novaops-hr-kb-{EMBEDDINGS}"
TOP_K = 4


def embed_query(text: str) -> list[float]:
    """Embed a search question. Retrieval embedding models are asymmetric: a
    question and the passage that answers it are embedded differently, so the
    query side asks for the "query" variant (see providers.py). The index and the
    query must also use the SAME model, or the vector geometry is meaningless."""
    return call_embedding([text], kind="query")[0]


# Both embed functions go through call_embedding (00-common/embeddings.py), which
# waits and tries again on a rate limit (Gemini's free tier counts every text in a
# batch, 100 a minute, so a 400-chunk ingest runs into it) or a busy service (NVIDIA's
# 503). Never another model.
def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed a batch of document chunks — the "passage" side — in ONE call.
    Returned in input order, so vector i belongs to texts[i]."""
    return call_embedding(texts, kind="passage")


def embedding_dimension() -> int:
    """The vector width of the configured embedding model — NVIDIA's is 2048,
    Gemini's 3072, Titan's 1024. The index mapping has to declare it, so we
    measure it with one probe call rather than hard-code a number that breaks the
    day someone switches LLM_EMBEDDINGS."""
    return len(embed_query("dimension probe"))


def _aoss_session() -> boto3.Session:
    """The AWS session for OpenSearch Serverless — the only part of this lab that
    needs AWS. If OPENSEARCH_AWS_* is set, sign aoss requests (both control- and
    data-plane) with those keys: a dedicated IAM user for the store. Otherwise
    fall back to the default AWS session (your AWS_* keys, e.g. the ones from
    Lesson 2's Bedrock homework, if you gave that user aoss access instead)."""
    key = os.environ.get("OPENSEARCH_AWS_ACCESS_KEY_ID")
    secret = os.environ.get("OPENSEARCH_AWS_SECRET_ACCESS_KEY")
    if key and secret:
        return boto3.Session(
            aws_access_key_id=key, aws_secret_access_key=secret, region_name=REGION
        )
    return boto3.Session(region_name=REGION)


def resolve_endpoint() -> str:
    """The collection's endpoint URL.

    We look it up by OPENSEARCH_COLLECTION via the control plane rather than
    hard-coding it — because deleting and recreating the collection (the optional
    teardown in manage.py, or a console recreate) yields a NEW endpoint. Resolving
    by name means that never needs a .env edit. (Set OPENSEARCH_ENDPOINT to override
    the lookup if you ever want to pin a specific endpoint.)"""
    override = os.environ.get("OPENSEARCH_ENDPOINT")
    if override:
        return override
    name = os.environ.get("OPENSEARCH_COLLECTION")
    if not name:
        raise SystemExit("Set OPENSEARCH_COLLECTION in .env (see 00-aws-setup.md).")
    aoss = _aoss_session().client("opensearchserverless")
    details = aoss.batch_get_collection(names=[name]).get("collectionDetails", [])
    if not details:
        raise SystemExit(
            f"Collection '{name}' not found. Create it in the console "
            "(00-aws-setup.md, Step 2)."
        )
    endpoint = details[0].get("collectionEndpoint")
    if not endpoint:
        raise SystemExit(f"Collection '{name}' is {details[0].get('status')} — wait for ACTIVE.")
    return endpoint


def opensearch_client() -> OpenSearch:
    """Client for the OpenSearch Serverless collection, authenticated with SigV4.

    The service name is 'aoss' (OpenSearch Serverless); a managed OpenSearch
    *domain* would use 'es'. AWSV4SignerAuth signs every request with your AWS
    credentials — there is no username/password."""
    host = resolve_endpoint().replace("https://", "").replace("http://", "").rstrip("/")
    credentials = _aoss_session().get_credentials()
    auth = AWSV4SignerAuth(credentials, REGION, "aoss")
    return OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        pool_maxsize=20,
        # NextGen Serverless scales to zero when idle; the first request after an
        # idle period warms capacity up (~10 s), which overruns the default 10 s
        # timeout. Give it room and retry on timeout so a cold start doesn't fail.
        timeout=120,
        max_retries=3,
        retry_on_timeout=True,
    )
