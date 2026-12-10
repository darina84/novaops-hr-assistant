"""call_llm() and validate_llm(): the course's model call, as Lesson 3 left it.

This is Lesson 3's llm_failover.py, renamed (Lesson 3 built it in three steps: llm.py,
llm_validate.py, llm_failover.py). `tools` and `tool_choice` are two more lines of the
same block, passed on to the provider as they are. One thing was added since: a provider
marked writes_null_as_text in providers.py writes the text "None" for a tool argument
it leaves empty, and null_text_to_null() reads it back as null before the answer returns.

    LLM_PRIMARY=nvidia       # answers every call
    LLM_SECONDARY=gemini     # takes over when PRIMARY fails

A call chooses by its model line:

    model=PRIMARY_MODEL                 # that model only (retried later if it fails)
    model=PRIMARY_MODEL_WITH_FALLBACK   # that model, then its backups, then SECONDARY

Two layers, one after the other, each owning one kind of infrastructure failure:

    PRIMARY, up to 4 tries  ->  each backup (NVIDIA_FALLBACK_MODEL_ID), 1 try  ->  SECONDARY, 1 try
    (Tenacity)                  (LiteLLM's Router, from here on)

  - Tenacity RETRIES LATER, as in Lesson 2: a busy primary (429, 503, a timeout) is
    tried again after a wait, 4 tries in all. An error a wait can't fix (400, 401,
    404) isn't retried.
  - The Router SWITCHES model when the primary is still failing: its backups on
    the same key, then SECONDARY, one try each, straight down the chain.

Bad OUTPUT is neither of these: validate_llm() checks it, and the caller decides.
"""

import json
import logging

import litellm
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from providers import (PRIMARY_MODEL, PROVIDERS, SECONDARY_MODEL, backup_kwargs, backup_model_ids,
                       call_kwargs, is_configured, model_id)

# The two model names a call can give for the primary provider: alone, or with the
# chain behind it. And the Router's names for PRIMARY's backup models, in order:
# "nvidia-backup", then "nvidia-backup-2", one per ID in NVIDIA_FALLBACK_MODEL_ID.
PRIMARY_MODEL_WITH_FALLBACK = f"{PRIMARY_MODEL}+fallback"
BACKUP = f"{PRIMARY_MODEL}-backup"
BACKUPS = {(BACKUP if i == 0 else f"{BACKUP}-{i + 1}"): backup_id
           for i, backup_id in enumerate(backup_model_ids(PRIMARY_MODEL))}

# When the last model fails too, the Router logs a multi-line ERROR block of its
# own before raising. The exception still reaches the caller, which reports it in
# one line, so the log is muted.
logging.getLogger("LiteLLM Router").setLevel(logging.CRITICAL)

# Same classification as Lesson 2's retry exercise: could the same request succeed later?
RETRYABLE = (
    litellm.RateLimitError,
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
)


def is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, RETRYABLE)


def announce_retry(retry_state) -> None:
    # A retry must never be silent: the caller would only see a slow call.
    exc = retry_state.outcome.exception()
    print(
        f"  [llm] {retry_state.args[0]}: attempt {retry_state.attempt_number} failed: {type(exc).__name__}"
        f" — retrying in {retry_state.next_action.sleep:.1f}s",
        flush=True,
    )


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1, max=8),
    retry=retry_if_exception(is_retryable),
    before_sleep=announce_retry,
    reraise=True,
)
def call_retried(model: str, reasoning: str, request: dict):
    """One model, retried later under Lesson 2's policy."""
    return router_for(reasoning).completion(model=model, **request)


def call_llm(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    reasoning: str = "off",
    system: str | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    response_format: dict | None = None,
    temperature: float | None = None,
    stream: bool = False,
    **extra,
):
    """One model call: retried later, then switched to the fallbacks. `extra` goes to the Router unchanged."""
    provider = PRIMARY_MODEL if model == PRIMARY_MODEL_WITH_FALLBACK else model
    request = {
        # No call_kwargs here: each Router group carries its own provider's settings.
        # The messages are built for the primary (with its NVIDIA patch, if it needs one),
        # and every fallback gets the same: a model that reads the schema itself doesn't mind.
        **build_request(provider, reasoning, system, messages, tools, tool_choice,
                        response_format, max_tokens, temperature, stream),
        # Tenacity is the only retry layer: none from LiteLLM, none from the OpenAI
        # SDK underneath it (each attempt would otherwise be up to 3 requests). And
        # a cap on each attempt, so a hung request fails into the policy instead of
        # waiting. A call can still pass its own timeout=; the caller's value wins.
        "num_retries": 0,
        "max_retries": 0,
        "timeout": 60,
        **extra,
    }
    chain = fallback_chain(reasoning)
    if model != PRIMARY_MODEL_WITH_FALLBACK or not chain:
        response = call_retried(provider, reasoning, request)
    else:
        try:
            response = call_retried(PRIMARY_MODEL, reasoning, request)
        except Exception as exc:  # retries spent, or an error no wait would fix: switch either way
            # A fallback must never be silent: the answer will come from a different model.
            print(f"  [llm] {describe(PRIMARY_MODEL)} failed ({type(exc).__name__}) — the chain: "
                  f"{', then '.join(describe(m) for m in chain)}", flush=True)
            try:
                response = router_for(reasoning).completion(model=chain[0], **request)
            except Exception:
                # The Router tried each model of the chain once, in order, and none answered.
                for name in chain:
                    print(f"  [llm] {describe(name)} failed too", flush=True)
                raise
            # The Router reports only who answered: every model before it in the chain failed.
            served = served_by(response)
            for name in chain[:chain.index(served) if served in chain else len(chain)]:
                print(f"  [llm] {describe(name)} failed too", flush=True)
            print(f"  [llm] {describe(served)} answered", flush=True)
    response = print_stream(response, request["messages"]) if stream else response
    if tools and PROVIDERS[provider_of(served_by(response))].writes_null_as_text:
        response = null_text_to_null(response, tools)
    return response


def provider_of(name: str) -> str:
    """The provider behind a name the Router reports: "nvidia-backup-2" is NVIDIA's."""
    return PRIMARY_MODEL if name in BACKUPS else name


def null_text_to_null(response, tools: list[dict]):
    """For a provider marked writes_null_as_text in providers.py: where a tool's own schema
    allows null, the text "None" or "null" in an argument is read as null, so a tool never
    searches for "None"."""
    nullable = {tool["function"]["name"]: {name for name, field in tool["function"]["parameters"].get("properties", {}).items()
                                           if allows_null(field)} for tool in tools}
    for call in response.choices[0].message.tool_calls or []:
        fields = nullable.get(call.function.name)
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            continue  # not JSON at all: the caller sees it as the model sent it
        if fields and isinstance(arguments, dict):
            fixed = {k: None if k in fields and v in ("None", "null") else v for k, v in arguments.items()}
            if fixed != arguments:
                call.function.arguments = json.dumps(fixed)
    return response


def allows_null(field: dict) -> bool:
    """Whether one property of a JSON Schema accepts null: "type": [..., "null"], or an anyOf with null in it."""
    kind = field.get("type")
    return kind == "null" or (isinstance(kind, list) and "null" in kind) or any(allows_null(f) for f in field.get("anyOf", []))


def fallback_chain(reasoning: str) -> list[str]:
    """PRIMARY's backups in order, then SECONDARY if it's configured and offers this reasoning level."""
    chain = list(BACKUPS)
    if SECONDARY_MODEL != PRIMARY_MODEL and is_configured(SECONDARY_MODEL):
        try:
            call_kwargs(SECONDARY_MODEL, reasoning)
            chain.append(SECONDARY_MODEL)
        except ValueError:
            pass  # SECONDARY doesn't offer that reasoning level
    return chain


def build_router(reasoning: str) -> litellm.Router:
    """One Router group per model a call can name, and the chain behind the primary.

    Each group carries its own provider's settings from providers.py, which
    matters here: NVIDIA's thinking-off flag makes Gemini answer 400, so it must
    travel with the NVIDIA models only, never with the request. That is also why
    there is one Router per reasoning level.
    """
    groups = {}
    for name in PROVIDERS:
        if is_configured(name):
            try:
                groups[name] = call_kwargs(name, reasoning)
            except ValueError:
                pass  # this provider doesn't offer that reasoning level
    if PRIMARY_MODEL not in groups:
        groups[PRIMARY_MODEL] = call_kwargs(PRIMARY_MODEL, reasoning)  # raises, with the reason
    for name, backup in zip(BACKUPS, backup_kwargs(PRIMARY_MODEL, reasoning)):
        groups[name] = backup
    # The Router's chain starts AFTER the primary: Tenacity has already had its tries.
    chain = fallback_chain(reasoning)
    return litellm.Router(
        model_list=[{"model_name": name, "litellm_params": params} for name, params in groups.items()],
        fallbacks=[{chain[0]: chain[1:]}] if len(chain) > 1 else [],
    )


_routers: dict[str, litellm.Router] = {}


def router_for(reasoning: str = "off") -> litellm.Router:
    """One Router per reasoning level, built on first use."""
    if reasoning not in _routers:
        _routers[reasoning] = build_router(reasoning)
    return _routers[reasoning]


def build_request(provider, reasoning, system, messages, tools, tool_choice,
                  response_format, max_tokens, temperature, stream) -> dict:
    """The request itself, everything but the provider's settings."""
    if system is not None:
        if any(message.get("role") == "system" for message in messages):
            raise ValueError("Pass the system prompt as system=..., not inside messages.")
        # The API takes the system prompt as the first message. Keeping it out of
        # `messages` lets a loop resend its conversation without carrying it along.
        messages = [{"role": "system", "content": system}, *messages]
    request = {"messages": messages, "max_tokens": max_tokens, "stream": stream}
    if tools is not None:
        request["tools"] = tools
    if tool_choice is not None:
        if tools is None:
            raise ValueError("tool_choice needs tools.")
        # A tool's name forces that tool. The dict is OpenAI's format; LiteLLM
        # translates it, and "required", for each provider.
        if tool_choice not in ("auto", "required", "none"):
            tool_choice = {"type": "function", "function": {"name": tool_choice}}
        request["tool_choice"] = tool_choice
    if response_format is not None:
        request["response_format"] = response_format
        if not PROVIDERS[provider].sees_schema:
            request["messages"] = nvidia_structured_output_patch(request["messages"], response_format)
    # A reasoning model samples for itself while it thinks, so providers ignore or
    # reject temperature then, and a few models refuse it outright.
    if temperature is not None and reasoning == "off" and PROVIDERS[provider].takes_temperature:
        request["temperature"] = temperature
    return request


def nvidia_structured_output_patch(messages: list[dict], response_format: dict) -> list[dict]:
    """The messages, with the schema's descriptions added to the end of the last user message.

    For a provider whose model never reads the schema (sees_schema=False in providers.py:
    NVIDIA). Only this request changes: the caller's conversation keeps no copy.
    """
    descriptions = schema_descriptions(response_format.get("json_schema", {}).get("schema", {}))
    if not descriptions:  # a schema without descriptions (01's) has nothing to add
        return messages
    *earlier, last = messages
    if last.get("role") == "user" and isinstance(last.get("content"), str):
        return [*earlier, {**last, "content": f"{last['content']}\n\n{descriptions}"}]
    return [*messages, {"role": "user", "content": descriptions}]


def schema_descriptions(schema: dict) -> str:
    """The schema's descriptions as plain text, one line per field ("" if it has none).

    Short lines rather than the schema's own JSON: about a third of the tokens, and
    the model followed the descriptions at least as well in testing.
    """
    lines = list(description_lines(schema))
    return "How to fill in each field of your answer:\n" + "\n".join(lines) if lines else ""


def description_lines(schema: dict, root: dict | None = None, path: str = ""):
    """Walk the schema: one "- path: description (one of: ...)" line per described field."""
    root = root or schema
    if "$ref" in schema:  # a shared definition ($defs): follow it, keeping this field's own description
        schema = root["$defs"][schema["$ref"].split("/")[-1]] | {k: v for k, v in schema.items() if k != "$ref"}
    for option in schema.get("anyOf", []):  # "an object, or null": describe the object's fields
        if "$ref" in option or "properties" in option:
            yield from description_lines(option | {k: v for k, v in schema.items() if k == "description"}, root, path)
            return
    if path and "description" in schema:
        # An enum's values matter to the model too: "Other if not on this list" needs the list.
        values = schema.get("enum") or [v for option in schema.get("anyOf", []) for v in option.get("enum", [])]
        allowed = f" (one of: {', '.join(json.dumps(v) for v in values)})" if values else ""
        yield f"- {path}: {schema['description']}{allowed}"
    for name, sub in schema.get("properties", {}).items():
        yield from description_lines(sub, root, f"{path}.{name}" if path else name)
    if isinstance(schema.get("items"), dict):
        yield from description_lines(schema["items"], root, f"{path}[]")


def print_stream(stream, messages: list[dict]):
    """Print the answer as it arrives, then rebuild one ordinary response from the chunks.

    The rebuilt response has the usual shape (choices[0].message, finish_reason,
    usage), so the code after the call is the same streamed or not.
    """
    chunks, printed = [], False
    for chunk in stream:
        chunks.append(chunk)
        # Chunks that only open the answer or only carry token counts have no text.
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            print(text, end="", flush=True)
            printed = True
    if printed:
        print()
    rebuilt = litellm.stream_chunk_builder(chunks, messages=messages)
    # Keep the Router's record of which model answered (see served_by).
    rebuilt._hidden_params = {**rebuilt._hidden_params, **stream._hidden_params}
    return rebuilt


def served_by(response) -> str:
    """Which model actually answered: the one the call named, a backup or SECONDARY.

    The Router reports it in a response header it adds; `_hidden_params` is
    where LiteLLM keeps that metadata.
    """
    headers = response._hidden_params.get("additional_headers") or {}
    return headers.get("x-litellm-model-group", PRIMARY_MODEL)


def model_id_of(name: str) -> str | None:
    """The model ID behind any name a call can give: a provider, the fallback chain, or a backup."""
    if name in BACKUPS:
        return BACKUPS[name]
    return model_id(PRIMARY_MODEL if name == PRIMARY_MODEL_WITH_FALLBACK else name)


def describe(name: str) -> str:
    """'nvidia+fallback (nvidia/nemotron-3.5-super-vl-120b-a12b)': a model name and its ID."""
    return f"{name} ({model_id_of(name)})"


def validate_llm(answer_text: str, schema: type[BaseModel], context: dict | None = None) -> tuple[BaseModel | None, list[str]]:
    """Check a structured answer against a Pydantic class.

    Returns (the object, []) when it's valid, or (None, the problems) when it isn't.
    Each problem names where it is and what's wrong, phrased so a repair message can
    quote it back to the model. Invalid JSON (usually a cut-off answer) is a problem
    too, not an exception. `context` reaches the class's validators: a rule that
    needs more than the answer (the source document, say) reads it from there.
    """
    try:
        return schema.model_validate_json(answer_text, context=context), []
    except ValidationError as exc:
        return None, [
            f"{'/'.join(map(str, error['loc'])) or 'record'}: {error['msg'].removeprefix('Value error, ')}"
            for error in exc.errors()
        ]
