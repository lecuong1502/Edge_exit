"""A small byte-level BPE tokenizer trained in-process, so tests need no download."""

from __future__ import annotations

CORPUS = [
    "Wait, let me check. wait Hmm, alternatively we can verify it.",
    "</think>\n\nThe answer is \\boxed{4}.",
    "So the total is 12.\n\nWait, that is wrong.\n\nLet me make sure.",
    "Okay, but no. Hold on. To confirm, use another way. Double-check.",
    "<think>\nFirst, 2 + 2 = 4.\n</think>\nFinal answer: 4",
    # Lines ending in a blank line, so BPE learns "\n\n" tokens as real tokenizers have.
    "So the total is 12.\n\n",
    "Wait.\n\n",
] * 20

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% if think %}<think>\n{% endif %}{% endif %}"
)


def tiny_tokenizer(think_special: bool):
    """``think_special``: whether "<think>" and "</think>" are single special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = ["<|eos|>", "<|user|>", "<|system|>", "<|assistant|>", "<|end|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|eos|>")
    if think_special:
        fast.add_special_tokens({"additional_special_tokens": ["<think>", "</think>"]})
    fast.chat_template = CHAT_TEMPLATE
    return fast
