"""LLM calls over Ollama: plain text and JSON (structured output). The only module that talks
to the LLM server, so moving to an API LLM or vLLM means changing this file only.

Every call sets ``num_ctx`` explicitly, sends ``think`` (Qwen3.5 thinks by default), retries
with exponential backoff, and logs tokens per second.
"""

import json
import logging
import time
from functools import lru_cache
from string import Template

import ollama

from rpa.config import resolve_path

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_client(host: str, timeout_s: float) -> ollama.Client:
    """Return a cached Ollama client for ``host``."""
    return ollama.Client(host=host, timeout=timeout_s)


def llm_options(cfg: dict, role: str) -> dict:
    """Keyword options for ``generate`` for one role (synthetic | summarize | judge)."""
    c = cfg["llm"]
    return {
        "num_ctx": c["num_ctx"][role],
        "num_predict": c["num_predict"][role],
        "temperature": c["temperature"][role],
        "presence_penalty": c["presence_penalty"],
        "think": c["think"],
        "keep_alive": c["keep_alive"],
        "host": c["host"],
        "timeout_s": c["timeout_s"],
        "max_retries": c["max_retries"],
        "retry_backoff_s": c["retry_backoff_s"],
        "seed": cfg["seed"],
    }


def load_prompt(cfg: dict, path: str) -> Template:
    """Read a versioned prompt file (``$name`` placeholders) as a string.Template."""
    return Template(resolve_path(cfg, path).read_text())


def log_speed(model: str, response) -> dict:
    """Log and return token counts and generation speed from an Ollama response."""
    seconds = (response.eval_duration or 0) / 1e9
    stats = {
        "prompt_tokens": response.prompt_eval_count or 0,
        "output_tokens": response.eval_count or 0,
        "tokens_per_s": round((response.eval_count or 0) / seconds, 1) if seconds else 0.0,
    }
    logger.debug(
        "%s: %d prompt + %d output tokens, %.1f tok/s",
        model,
        stats["prompt_tokens"],
        stats["output_tokens"],
        stats["tokens_per_s"],
    )
    return stats


def generate_raw(prompt: str, model: str, *, num_ctx: int, format=None, **opts):
    """One Ollama generate call with retries. Returns the raw response object.

    Retries any error (server down, timeout) ``max_retries`` times, waiting
    ``retry_backoff_s * 2**attempt`` seconds between attempts.
    """
    client = get_client(opts.get("host", "http://localhost:11434"), opts.get("timeout_s", 300))
    options = {"num_ctx": num_ctx}
    for key in ("num_predict", "temperature", "presence_penalty", "seed"):
        if opts.get(key) is not None:
            options[key] = opts[key]
    retries, backoff = opts.get("max_retries", 4), opts.get("retry_backoff_s", 2.0)
    for attempt in range(retries + 1):
        try:
            return client.generate(
                model=model,
                prompt=prompt,
                system=opts.get("system"),
                format=format,
                options=options,
                think=opts.get("think"),
                keep_alive=opts.get("keep_alive"),
            )
        except Exception as err:  # noqa: BLE001 - any server error is retried
            if attempt == retries:
                raise
            wait = backoff * 2**attempt
            logger.warning("%s call failed (%s); retry %d in %.0fs", model, err, attempt + 1, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def generate(prompt: str, model: str, **opts) -> str:
    """Generate plain text. ``opts`` come from ``llm_options`` (must include num_ctx)."""
    response = generate_raw(prompt, model, **opts)
    log_speed(model, response)
    return response.response.strip()


def generate_json(prompt: str, model: str, schema: dict, **opts) -> dict:
    """Generate JSON that follows ``schema`` (Ollama structured outputs) and parse it.

    A reply that is not valid JSON or misses required keys is retried like a server error.
    The retry changes the seed (``seed + attempt``) so a bad sample is not simply repeated.
    The returned dict carries the call's token stats under ``"_llm"``.
    """
    retries, seed = opts.get("max_retries", 4), opts.get("seed")
    for attempt in range(retries + 1):
        call_opts = {**opts, "seed": None if seed is None else seed + attempt}
        response = generate_raw(prompt, model, format=schema, **call_opts)
        try:
            data = json.loads(response.response)
            missing = [k for k in schema.get("required", []) if not str(data.get(k, "")).strip()]
            if missing:
                raise ValueError(f"missing keys {missing}")
            return {**data, "_llm": log_speed(model, response)}
        except (json.JSONDecodeError, ValueError, AttributeError) as err:
            logger.warning("%s returned unusable JSON (%s); attempt %d", model, err, attempt + 1)
    raise ValueError(f"{model} did not return valid JSON after {retries + 1} attempts")


def string_schema(*keys: str) -> dict:
    """JSON schema for an object with the given required string fields."""
    return {
        "type": "object",
        "properties": {k: {"type": "string"} for k in keys},
        "required": list(keys),
    }
