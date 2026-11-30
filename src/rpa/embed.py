"""Tokenizer and embedding-model helpers, cached with lru_cache.

Two model families:
- sentence-transformers models (MiniLM, BGE): ``load_embedder`` + ``embed_texts``.
- SPECTER2: a BERT base plus a small bottleneck adapter per task. The ``adapters`` library pins
  transformers 4.x (we run 5.x), so ``attach_bottleneck_adapter`` applies the adapter weights
  directly; checked once against the reference library (identical vectors).
"""

import json
import logging
import re
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


def pick_device(preferred: str = "auto") -> str:
    """Return "mps" when available (or requested), else "cpu"."""
    if preferred not in ("auto", "mps", "cpu"):
        raise ValueError(f"device must be auto, mps or cpu, got {preferred!r}")
    if preferred == "cpu":
        return "cpu"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=4)
def load_tokenizer(name: str):
    """Load (and cache) a fast tokenizer for counting and slicing text (no length warnings)."""
    return AutoTokenizer.from_pretrained(name, model_max_length=1_000_000)


def count_tokens(tokenizer, texts: list[str], batch_size: int = 2048) -> np.ndarray:
    """Return the number of tokens (no special tokens) for each text."""
    counts = []
    for i in range(0, len(texts), batch_size):
        ids = tokenizer(texts[i : i + batch_size], add_special_tokens=False)["input_ids"]
        counts.extend(len(x) for x in ids)
    return np.array(counts, dtype=int)


@lru_cache(maxsize=4)
def load_embedder(
    name: str, device: str = "auto", max_seq_length: int = 256, revision: str | None = None
) -> SentenceTransformer:
    """Load (and cache) a sentence-transformers model on mps/cpu with a fixed max length."""
    model = SentenceTransformer(name, device=pick_device(device), revision=revision)
    model.max_seq_length = max_seq_length
    logger.info("Loaded %s on %s (max_seq_length=%d)", name, model.device, max_seq_length)
    return model


def embed_texts(
    model: SentenceTransformer, texts: list[str], batch_size: int = 64, normalize: bool = True
) -> np.ndarray:
    """Embed texts into a float32 array of shape (len(texts), dim), L2-normalized by default."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)


# ---------- SPECTER2 (BERT base + bottleneck adapter) ----------

# The adapter configuration this code implements (Pfeiffer-style, output adapter only).
SUPPORTED_ADAPTER = {
    "mh_adapter": False,
    "output_adapter": True,
    "original_ln_before": True,
    "original_ln_after": True,
    "residual_before_ln": True,
    "adapter_residual_before_ln": False,
    "ln_before": False,
    "ln_after": False,
    "non_linearity": "relu",
    "scaling": 1.0,
    "use_gating": False,
    "phm_layer": False,
}
ADAPTER_KEY = re.compile(
    r"encoder\.layer\.(\d+)\.output\.adapters\.[^.]+\.(adapter_down\.0|adapter_up)\."
)


def adapter_weights(repo: str, revision: str | None = None) -> dict[int, dict[str, torch.Tensor]]:
    """Download an AdapterHub adapter and return {layer: {down_w, down_b, up_w, up_b}}.

    Raises if its config is not the bottleneck variant ``attach_bottleneck_adapter`` implements.
    """
    config_path = Path(hf_hub_download(repo, "adapter_config.json", revision=revision))
    config = json.loads(config_path.read_text())
    wrong = {
        k: config["config"].get(k)
        for k, v in SUPPORTED_ADAPTER.items()
        if config["config"].get(k) != v
    }
    if wrong:
        raise ValueError(f"{repo}: unsupported adapter settings {wrong}")
    state = torch.load(
        hf_hub_download(repo, "pytorch_adapter.bin", revision=revision),
        map_location="cpu",
        weights_only=True,
    )
    layers: dict[int, dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        match = ADAPTER_KEY.search(key)
        if not match:
            raise ValueError(f"{repo}: unexpected weight {key}")
        part = "down" if match.group(2).startswith("adapter_down") else "up"
        layers.setdefault(int(match.group(1)), {})[f"{part}_{key.rsplit('.', 1)[1][0]}"] = tensor
    return layers


def adapter_output_forward(module, hidden_states: torch.Tensor, input_tensor: torch.Tensor):
    """BertOutput.forward with the bottleneck adapter (same maths as the adapters library):
    h = FFN output; a = up(relu(down(LN(h + x)))) + h; return LN(a + x)."""
    h = module.dropout(module.dense(hidden_states))
    adapted = module.adapter_up(torch.relu(module.adapter_down(module.LayerNorm(h + input_tensor))))
    return module.LayerNorm(adapted + h + input_tensor)


def attach_bottleneck_adapter(model, layers: dict[int, dict[str, torch.Tensor]]):
    """Add the adapter's down/up projections to every BERT layer's output block, in place."""
    for i, layer in enumerate(model.encoder.layer):
        w = layers[i]
        down = torch.nn.Linear(w["down_w"].shape[1], w["down_w"].shape[0])
        up = torch.nn.Linear(w["up_w"].shape[1], w["up_w"].shape[0])
        with torch.no_grad():
            down.weight.copy_(w["down_w"]), down.bias.copy_(w["down_b"])
            up.weight.copy_(w["up_w"]), up.bias.copy_(w["up_b"])
        out = layer.output
        out.add_module("adapter_down", down)
        out.add_module("adapter_up", up)
        out.forward = partial(adapter_output_forward, out)
    return model


@lru_cache(maxsize=4)
def load_specter2(
    base: str,
    adapter: str | None,
    device: str = "auto",
    revision: str | None = None,
    adapter_revision: str | None = None,
):
    """Load (and cache) SPECTER2 as (tokenizer, model), with ``adapter`` attached if given."""
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModel.from_pretrained(base, revision=revision, add_pooling_layer=False)
    if adapter:
        attach_bottleneck_adapter(model, adapter_weights(adapter, adapter_revision))
    model = model.to(pick_device(device)).eval()
    logger.info("Loaded %s + %s on %s", base, adapter or "no adapter", model.device)
    return tokenizer, model


@torch.no_grad()
def embed_specter2(
    tokenizer_model,
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 512,
    normalize: bool = True,
) -> np.ndarray:
    """CLS embeddings (model card) as float32 (len(texts), 768), L2-normalized by default."""
    tokenizer, model = tokenizer_model
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(model.device)
        cls = model(**batch).last_hidden_state[:, 0, :]
        out.append(torch.nn.functional.normalize(cls, dim=-1) if normalize else cls)
    return (
        torch.cat(out).float().cpu().numpy()
        if out
        else np.zeros((0, model.config.hidden_size), np.float32)
    )


def specter2_text(chunk_text: str, sep_token: str) -> str:
    """Chunk text "title\nbody" -> "title[SEP]body", SPECTER2's title + abstract input format."""
    title, _, body = chunk_text.partition("\n")
    return f"{title}{sep_token}{body}" if body else title


def encode(spec: dict, texts: list[str], role: str, device: str = "auto") -> np.ndarray:
    """Embed ``texts`` as queries or chunks (``role``) for one baseline system ``spec``.

    sentence_transformer: query_prefix on queries only. specter2: query adapter for queries,
    chunk adapter (or none) for chunks, title[SEP]body input for chunks.
    """
    if spec["kind"] == "sentence_transformer":
        model = load_embedder(spec["model"], device, spec["max_seq_length"], spec.get("revision"))
        prefix = spec.get("query_prefix", "") if role == "query" else ""
        return embed_texts(model, [prefix + t for t in texts], spec["batch_size"])
    if spec["kind"] == "specter2":
        adapter = spec["query_adapter" if role == "query" else "chunk_adapter"]
        rev = spec["query_adapter_revision" if role == "query" else "chunk_adapter_revision"]
        tm = load_specter2(spec["model"], adapter, device, spec.get("revision"), rev)
        if role == "chunk":
            texts = [specter2_text(t, tm[0].sep_token) for t in texts]
        return embed_specter2(tm, texts, spec["batch_size"], spec["max_seq_length"])
    raise ValueError(f"no encoder for kind {spec['kind']!r}")


def model_key(model: str, models_dir_name: str = "models") -> str:
    """Location-independent identity of a model: a local checkpoint path becomes the part from
    the models folder on ("models/minilm-ft/<run>/checkpoint-378"); a Hub id is unchanged.
    Caches and the index record use it, so moving or cloning the project keeps them valid."""
    parts = Path(model).parts
    if not Path(model).is_absolute() or models_dir_name not in parts:
        return model
    last = len(parts) - 1 - parts[::-1].index(models_dir_name)
    return "/".join(parts[last:])


def encoder_spec(cfg: dict, model_path) -> dict:
    """System spec for a fine-tuned MiniLM at ``model_path`` (same settings as the MiniLM
    baseline). ``model`` is the resolved path (to load it, following the best-model link);
    ``model_key`` is its location-independent identity."""
    base = cfg["baselines"]["systems"][cfg["baselines"]["compare_to"]]
    resolved = str(Path(model_path).resolve())
    key = model_key(resolved, Path(cfg["paths"]["models_dir"]).name)
    return {**base, "model": resolved, "model_key": key, "revision": None}
