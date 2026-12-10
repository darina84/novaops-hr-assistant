"""The provider table: every provider this lab can call, and what each one needs.

LiteLLM gives every provider the same call — `litellm.completion(model=..., messages=...)`
— and picks the provider from the model string's prefix: `gemini/...`,
`bedrock/...`, `openai/...`. What it can NOT hide is that providers still differ in
a few settings, and this table is where those differences live:

  - credentials: each provider reads its own key (or AWS credentials + region);
  - reasoning: some models think unless told not to, and "off", "low", "medium"
    and "high" are spelled differently per provider (or don't exist);
  - temperature: a few models refuse it;
  - null: one provider writes the text "None" where a tool argument should be null.

A call names a provider, never a model string: `model="gemini"` means "Gemini's
model, as .env sets it". Which provider answers by default is one word in .env:

    LLM_PRIMARY=nvidia      # answers every call
    LLM_SECONDARY=gemini    # the fallback (Lesson 3 onward)

Model IDs stay in .env too (NVIDIA_MODEL_ID, GEMINI_MODEL_ID, ...), because provider
catalogues change faster than this code: NVIDIA retires models on a schedule.
"""

import logging
import os
from dataclasses import dataclass, field

import litellm
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# LiteLLM prints a "Give Feedback / Get Help" banner on every error. The error
# itself still raises; this only silences the banner.
litellm.suppress_debug_info = True
# LiteLLM also logs warnings of its own, which read like errors mid-demo.
# Real errors still raise as exceptions.
logging.getLogger("LiteLLM").setLevel(logging.ERROR)

REASONING_LEVELS = ("off", "low", "medium", "high")


@dataclass(frozen=True)
class Provider:
    prefix: str                       # LiteLLM's name for the provider
    model_var: str                    # the .env variable holding the model ID
    required_vars: tuple[str, ...]    # the provider counts as configured when all are set
    credentials: dict = field(default_factory=dict)
    reasoning_off: dict = field(default_factory=dict)
    # How "low", "medium" and "high" are sent. None: as LiteLLM's portable
    # `reasoning_effort`, which it translates per provider. A dict: the provider
    # has no levels, only "on", and every level is sent like this.
    reasoning_on: dict | None = None
    reasoning_levels: tuple[str, ...] = ("low", "medium", "high")
    takes_temperature: bool = True
    # Does the model read the JSON Schema in `response_format`? False: the provider
    # only uses it to constrain the output, so call_llm writes the field descriptions
    # into the prompt itself.
    sees_schema: bool = True
    # Whether its model writes the text "None" for a tool argument it leaves empty, where
    # JSON has null (measured 2026-11-05 on NVIDIA: 6 of 6 calls). llm.py reads it back as null.
    writes_null_as_text: bool = False
    backup_model_var: str | None = None  # backup models on the same account, comma-separated (llm.py tries them next, in order)


PROVIDERS = {
    "nvidia": Provider(
        # NVIDIA speaks OpenAI's protocol (that's why 01 and 02 could call it
        # directly), so we use LiteLLM's generic "openai" route pointed at NVIDIA's
        # URL. LiteLLM also has a dedicated `nvidia_nim/` route, but in LiteLLM 1.100
        # that route always lets the OpenAI SDK underneath retry failed requests
        # twice on its own, even when told not to. Lesson 2's retry exercise needs
        # those hidden retries off, and this route honours that.
        prefix="openai",
        model_var="NVIDIA_MODEL_ID",
        # NVIDIA limits requests and capacity PER MODEL: when the default is overloaded
        # (503) or at its limit (429), a second model on the same key usually still
        # answers. llm.py tries it before falling back to another provider.
        backup_model_var="NVIDIA_FALLBACK_MODEL_ID",
        required_vars=("NVIDIA_API_KEY",),
        credentials={
            "api_key": os.getenv("NVIDIA_API_KEY"),
            "api_base": os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        },
        # Nemotron reasons by DEFAULT, so "off" has to be asked for. This field is
        # NVIDIA-only: sent to Gemini, the same request fails with a 400. That is
        # why it lives here, per provider, and never in an exercise's call.
        reasoning_off={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        # Nemotron has no levels, only this on/off switch, and LiteLLM refuses its
        # portable `reasoning_effort` on this route. So low, medium and high all mean
        # "on" here. (NVIDIA can cap the thinking instead: "reasoning_budget" in the
        # same dict, measured working on 2026-10-15.)
        reasoning_on={"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        # NVIDIA's servers turn the schema into a grammar for the output and
        # never show it to the model: no description reaches it. Measured on 2026-10-27,
        # Super and Ultra alike: a field `test` described as "the vendor's company name"
        # came back "test" until the description was in the prompt.
        sees_schema=False,
        writes_null_as_text=True,
    ),
    "gemini": Provider(
        prefix="gemini",
        model_var="GEMINI_MODEL_ID",
        required_vars=("GOOGLE_API_KEY",),
        # Passed explicitly: LiteLLM's own default name is GEMINI_API_KEY.
        credentials={"api_key": os.getenv("GOOGLE_API_KEY")},
        # Flash-Lite doesn't think unless asked, so "off" needs nothing. Its three
        # levels are real: on Lesson 2's invoice question, ~750, ~1,250 and ~1,700
        # output tokens.
        # LiteLLM 1.106+ refuses `temperature` for this model, so call_llm drops it.
        takes_temperature=False,
    ),
    "bedrock": Provider(
        prefix="bedrock",
        model_var="BEDROCK_MODEL_ID",
        required_vars=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        # LiteLLM calls Bedrock through boto3, which reads the AWS keys from the
        # environment itself. The region is passed because LiteLLM's own default
        # variable is AWS_REGION_NAME, not the course's AWS_REGION.
        credentials={"aws_region_name": os.getenv("AWS_REGION", "us-east-1")},
        # Nova 2 Lite doesn't think unless asked. Its "high" refuses any max_tokens,
        # and every call in this course sends one, so it isn't offered. "medium"
        # spent over 6,000 tokens on Lesson 2's invoice question.
        reasoning_levels=("low", "medium"),
    ),
    # Optional extras for Lesson 2's provider comparison. Same call, one more table row each.
    "openai": Provider(
        prefix="openai",
        model_var="OPENAI_MODEL_ID",
        required_vars=("OPENAI_API_KEY",),
        credentials={"api_key": os.getenv("OPENAI_API_KEY")},
        # GPT-5.6 models reason by default; "none" switches it off.
        reasoning_off={"reasoning_effort": "none"},
    ),
    "anthropic": Provider(
        prefix="anthropic",
        model_var="ANTHROPIC_MODEL_ID",
        required_vars=("ANTHROPIC_API_KEY",),
        credentials={"api_key": os.getenv("ANTHROPIC_API_KEY")},
        # Claude Sonnet 5 / Opus 5 think by default: "on" leaves that as it is.
        reasoning_off={"thinking": {"type": "disabled"}},
        reasoning_on={},
        # These models reject any non-default `temperature`, so call_llm drops it.
        takes_temperature=False,
    ),
    "ollama": Provider(
        prefix="ollama",
        model_var="OLLAMA_MODEL_ID",
        required_vars=(),
        # A model running on your own machine: no key, just the local server's address.
        credentials={"api_base": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")},
        reasoning_levels=(),
    ),
}

# ── Helpers: they read the table above, plus .env ────────────────────────────

# The provider that answers by default, from .env. It is a provider's name, and
# that is how a call picks its model: model=PRIMARY_MODEL means "the model
# NVIDIA_MODEL_ID names" when LLM_PRIMARY=nvidia.
PRIMARY_MODEL = os.getenv("LLM_PRIMARY", "nvidia")
# Takes over when the primary fails: the last step of llm.py's fallback chain.
SECONDARY_MODEL = os.getenv("LLM_SECONDARY", "gemini")


def is_configured(name: str) -> bool:
    """True when .env sets this provider's model ID and keys, so loops can skip the rest."""
    provider = PROVIDERS[name]
    return all(os.getenv(var) for var in (provider.model_var, *provider.required_vars))


def model_id(name: str) -> str | None:
    """The model ID .env gives this provider, e.g. 'nvidia/nemotron-3.5-super-vl-120b-a12b'."""
    return os.getenv(PROVIDERS[name].model_var)


def reasoning_kwargs(name: str, reasoning: str) -> dict:
    """The provider's own spelling of one reasoning level."""
    provider = PROVIDERS[name]
    if reasoning == "off":
        return provider.reasoning_off
    if reasoning not in REASONING_LEVELS:
        raise ValueError(f"reasoning={reasoning!r}: choose one of {', '.join(REASONING_LEVELS)}")
    if reasoning not in provider.reasoning_levels:
        offered = ", ".join(("off", *provider.reasoning_levels))
        raise ValueError(f"{name} has no reasoning={reasoning!r} in this course. Choose one of: {offered}")
    # Only-on providers (NVIDIA) get their own switch; the rest get LiteLLM's portable one.
    return provider.reasoning_on if provider.reasoning_on is not None else {"reasoning_effort": reasoning}


def call_kwargs(name: str, reasoning: str = "off") -> dict:
    """Everything `litellm.completion` needs to reach this provider, minus the request itself.

    The caller adds messages, max_tokens, ... and unpacks both: litellm.completion(**...).
    """
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider {name!r}. Choose one of: {', '.join(PROVIDERS)}")
    if not is_configured(name):
        provider = PROVIDERS[name]
        needed = ", ".join((provider.model_var, *provider.required_vars))
        raise RuntimeError(f"Provider {name!r} is not configured. Set {needed} in .env.")
    provider = PROVIDERS[name]
    settings = {
        "model": f"{provider.prefix}/{model_id(name)}",  # the prefix picks LiteLLM's route
        **provider.credentials,
        **reasoning_kwargs(name, reasoning),
    }
    if not provider.takes_temperature:
        # A fallback is sent the primary's request, temperature included. LiteLLM
        # drops it for this provider instead of refusing the whole call.
        settings["additional_drop_params"] = ["temperature"]
    return settings


# Backup models: other models on the same key, which llm.py tries before switching provider.

def backup_model_ids(name: str) -> list[str]:
    """The provider's backup model IDs, in the order .env lists them (comma-separated).

    Empty when the provider has no backup, or .env leaves its variable empty.
    """
    var = PROVIDERS[name].backup_model_var
    return [m.strip() for m in os.getenv(var, "").split(",") if m.strip()] if var else []


def backup_kwargs(name: str, reasoning: str = "off") -> list[dict]:
    """The provider's backup models: same key and settings, different model IDs."""
    return [{**call_kwargs(name, reasoning), "model": f"{PROVIDERS[name].prefix}/{m}"}
            for m in backup_model_ids(name)]


# ── Embeddings (Lesson 6 onward) ─────────────────────────────────────────────
#
# Chosen the same way as the chat model, by a tag in .env:
#
#     LLM_EMBEDDINGS=nvidia      # nvidia · gemini · bedrock
#
# Unlike chat there's no fallback: vectors from two embedding models live in
# different spaces, so an index built with one can only be searched with the same
# one. Switching provider means re-ingesting — which is why each lab names its
# index after this tag.

EMBEDDINGS = os.getenv("LLM_EMBEDDINGS", "nvidia")


@dataclass(frozen=True)
class EmbeddingProvider:
    prefix: str
    model_var: str
    required_vars: tuple[str, ...]
    credentials: dict = field(default_factory=dict)
    # Retrieval embedding models are asymmetric: a question and the passage that
    # answers it are embedded differently, and each provider spells the switch
    # its own way. In testing, NVIDIA's model without it scored a matching and an
    # unrelated passage almost the same (0.40 vs 0.37); with it, 0.39 vs 0.06.
    query: dict = field(default_factory=dict)
    passage: dict = field(default_factory=dict)


EMBEDDING_PROVIDERS = {
    "nvidia": EmbeddingProvider(
        prefix="openai",
        model_var="NVIDIA_EMBEDDING_MODEL_ID",
        required_vars=("NVIDIA_API_KEY",),
        credentials={
            "api_key": os.getenv("NVIDIA_API_KEY"),
            "api_base": os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        },
        # NVIDIA-only field, so it travels in extra_body.
        query={"extra_body": {"input_type": "query"}},
        passage={"extra_body": {"input_type": "passage"}},
    ),
    "gemini": EmbeddingProvider(
        prefix="gemini",
        model_var="GEMINI_EMBEDDING_MODEL_ID",
        required_vars=("GOOGLE_API_KEY",),
        credentials={"api_key": os.getenv("GOOGLE_API_KEY")},
        query={"task_type": "RETRIEVAL_QUERY"},
        passage={"task_type": "RETRIEVAL_DOCUMENT"},
    ),
    "bedrock": EmbeddingProvider(
        prefix="bedrock",
        model_var="BEDROCK_EMBEDDING_MODEL_ID",
        required_vars=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        credentials={"aws_region_name": os.getenv("AWS_REGION", "us-east-1")},
        # Titan v2 has no query/passage switch: both sides are embedded the same way.
    ),
}


def embedding_kwargs(kind: str, name: str = EMBEDDINGS) -> dict:
    """Everything `litellm.embedding` needs, minus `input`. `kind` is "query" or "passage"."""
    if name not in EMBEDDING_PROVIDERS:
        raise ValueError(f"Unknown embedding provider {name!r}. Choose one of: {', '.join(EMBEDDING_PROVIDERS)}")
    provider = EMBEDDING_PROVIDERS[name]
    needed = (provider.model_var, *provider.required_vars)
    if not all(os.getenv(var) for var in needed):
        raise RuntimeError(f"Embedding provider {name!r} is not configured. Set {', '.join(needed)} in .env.")
    return {
        "model": f"{provider.prefix}/{os.environ[provider.model_var]}",
        **provider.credentials,
        **(provider.query if kind == "query" else provider.passage),
    }
