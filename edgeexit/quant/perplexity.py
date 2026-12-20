"""Perplexity of a checkpoint over token windows (configs/quant.yaml, issue #15).

Hugging Face Transformers runs the checkpoint: a compressed-tensors checkpoint is loaded with
its weights decompressed to BF16, and an FP8 one also quantizes each Linear layer's input to
FP8 per token, as its config asks. The LM head runs over a few positions at a time, so that
the logits of a 2048-token window of a 152K vocabulary need not fit at once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

LOGIT_CHUNK = 256  # positions per LM-head call


def perplexity(model: Any, windows: Sequence[Sequence[int]]) -> dict[str, Any]:
    """exp of the mean negative log-likelihood of every token but each window's first.

    Each window is a separate sequence that starts with an empty cache.
    """
    import torch
    import torch.nn.functional as F

    if not windows:
        raise ValueError("no windows to score")
    device = next(model.parameters()).device
    nll = 0.0  # summed in float64 on the host, window by window
    tokens = 0
    with torch.inference_mode():
        # compressed-tensors decompresses the weights on the whole model's first forward pass;
        # the decoder and the LM head are called on their own below.
        model(input_ids=torch.tensor([list(windows[0][:1])], device=device))
        for window in windows:
            ids = torch.tensor([list(window)], device=device)
            hidden = model.model(input_ids=ids).last_hidden_state[0, :-1]
            targets = ids[0, 1:]
            for start in range(0, len(targets), LOGIT_CHUNK):
                logits = model.lm_head(hidden[start : start + LOGIT_CHUNK]).float()
                nll += F.cross_entropy(
                    logits, targets[start : start + LOGIT_CHUNK], reduction="sum"
                ).item()
            tokens += len(targets)
    mean = nll / tokens
    return {
        "perplexity": math.exp(mean),
        "mean_nll": mean,
        "tokens": tokens,
        "windows": len(windows),
    }
