"""OpenJev configuration: a Gemma 4 text-decoder config plus the OpenJev template settings.

Self-contained remote code for `AutoConfig.from_pretrained(repo, trust_remote_code=True)`.
Needs only transformers (>= 5.5, Gemma 4 support).
"""

from __future__ import annotations

from huggingface_hub.dataclasses import strict
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

SPECIAL_TOKENS = ["<|ctx|>", "<|/ctx|>", "<|q|>", "<|/q|>", "<|instr|>", "<|opt|>", "<|flag|>"]


@strict
class OpenJevConfig(Gemma4TextConfig):
    """Gemma 4 text decoder settings (the backbone) + OpenJev settings.

    template_token_ids: token ids of SPECIAL_TOKENS, in that order. Their input embeddings and
        Per-Layer Embedding rows live in the model's `template` module, not in the base tables.
    max_state_tokens: the `state` is cut to this many tokens (the training value).
    base_model: the Hugging Face id of the backbone the weights come from (metadata only).
    attention: "prism" (bidirectional shared block, isolated options; the only trained mode).
    embed_scale_dtype: the dtype the input-embedding scale sqrt(hidden_size) is rounded to.
        Training loaded Gemma 4 in bf16, which rounds the scale buffer (sqrt(1536) = 39.19 ->
        39.25), and the model was trained with that value; None = the exact value.
    """

    model_type = "openjev"

    template_token_ids: list[int] | None = None
    special_tokens: list[str] | None = None
    max_state_tokens: int = 2048
    base_model: str = "google/gemma-4-E2B-it"
    attention: str = "prism"
    openjev_run: str | None = None
    embed_scale_dtype: str | None = "bfloat16"

    def __post_init__(self, **kwargs):
        if self.special_tokens is None:
            self.special_tokens = list(SPECIAL_TOKENS)
        super().__post_init__(**kwargs)
