"""call_embedding(): every embedding call in the labs, with the provider's settings, retried.

Chat calls go through llm.py's call_llm, which retries a provider that is busy. An
embedding call needs the same: NVIDIA's embedding service answers 503 when it is
overloaded, and Gemini's free tier answers 429 after about 100 texts a minute. Without
a retry, one busy moment ends an ingest, or a single search, with a traceback. So every
embedding, the chunks at ingest and the question at search time, goes through here.

Retry only, never another model: an index can only be searched with the model that
built it, so a fallback to a different embedding model would return the wrong chunks
without any error.

    from embeddings import call_embedding
    vectors = call_embedding(["can I work a second job?"], kind="query")
"""
import litellm
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from providers import EMBEDDINGS, embedding_kwargs

# Errors a later attempt could fix: a rate limit (429), a busy service (503, 500), a
# timeout, a dropped connection. The same list as llm.py's, kept here so this file
# needs only providers.py. Anything else (a wrong key, a retired model's 410) fails at once.
RETRYABLE = (
    litellm.RateLimitError,
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
)
# Many short waits rather than a few long ones: about 2, 4, 8, then 15 s each,
# roughly 75 seconds in all before giving up with EmbeddingFailed.
ATTEMPTS = 8


class EmbeddingFailed(RuntimeError):
    """The embedding service kept failing after every retry: busy or down, not a bug."""


def announce_wait(retry_state) -> None:
    # A retry must never be silent: the caller would only see a slow call.
    exc = retry_state.outcome.exception()
    print(f"  [embed] {type(exc).__name__}: attempt {retry_state.attempt_number} of {ATTEMPTS},"
          f" retrying in {retry_state.next_action.sleep:.0f}s", flush=True)


@retry(
    retry=retry_if_exception_type(RETRYABLE),
    wait=wait_exponential_jitter(initial=2, max=15, jitter=1),
    stop=stop_after_attempt(ATTEMPTS),
    before_sleep=announce_wait,
    reraise=True,
)
def _embed(texts: list[str], kind: str, provider: str) -> list[list[float]]:
    response = litellm.embedding(input=texts, **embedding_kwargs(kind, provider))
    return [item["embedding"] for item in response.data]


def call_embedding(texts: list[str], kind: str, provider: str = EMBEDDINGS) -> list[list[float]]:
    """One vector per text, in order. `kind` is "passage" for documents to be searched,
    "query" for a question: retrieval models embed the two differently."""
    try:
        return _embed(texts, kind, provider)
    except RETRYABLE as exc:
        # Still failing after the last attempt: say what to do, not just what broke.
        raise EmbeddingFailed(
            f"Embedding failed after {ATTEMPTS} attempts ({type(exc).__name__}): the {provider} "
            "embedding service is busy or down. Wait a minute and run it again."
        ) from exc
