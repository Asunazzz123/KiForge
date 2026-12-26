from __future__ import annotations

import array
import sys
from pathlib import Path

from .io import atomic_json
from .models import ProcessedDocument


class TokenizerAdapter:
    """Byte fallback (256 byte IDs + EOS) or a pinned Hugging Face tokenizer.

    The byte fallback is dependency-free and lossless, but it is not a BPE
    baseline and is not comparable to token counts reported for GPT-2.
    """

    def __init__(self, spec: str, add_eos: bool, revision: str = "main") -> None:
        self.spec = spec
        self.add_eos = add_eos
        self.backend = "bytes"
        self.revision = revision
        self._tokenizer = None
        if spec != "bytes":
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("Hugging Face tokenizer requires: pip install -e '.[tokenizer]'") from exc
            self._tokenizer = AutoTokenizer.from_pretrained(spec, revision=revision)
            self.backend = "huggingface"
        self.eos_id = 256 if spec == "bytes" else self._tokenizer.eos_token_id
        if self.eos_id is None or int(self.eos_id) < 0:
            raise ValueError("Tokenizer must define a non-negative eos_token_id")
        self.eos_id = int(self.eos_id)
        if spec == "bytes":
            self.vocab_size = 257
        else:
            if len(self._tokenizer) <= self.eos_id:
                raise ValueError("Tokenizer length does not cover eos_token_id")
            vocab = self._tokenizer.get_vocab()
            self.vocab_size = max(int(self._tokenizer.vocab_size), max(vocab.values(), default=-1) + 1)

    def encode(self, text: str) -> list[int]:
        if self.spec == "bytes":
            values = list(text.encode("utf-8"))
        else:
            values = [int(value) for value in self._tokenizer.encode(text, add_special_tokens=False)]
        if self.add_eos:
            values.append(self.eos_id)
        return values


def pack_split(documents: list[ProcessedDocument], output: Path, tokenizer: TokenizerAdapter,
               sequence_length: int, dtype: str) -> dict:
    """Pack consecutive token streams, retaining every token and document EOS.

    Unlike fixed-length truncation, packing keeps the tail. Long sequences are
    split without adding an extra EOS inside a document. Document boundaries
    are represented by EOS; attention isolation is the trainer's responsibility.
    """
    ids = array.array("H" if dtype == "uint16" else "I")
    source_tokens = 0
    document_tokens = 0
    for document in documents:
        encoded = tokenizer.encode(document.text)
        ids.extend(encoded)
        source_tokens += len(encoded)
        document_tokens += 1
    padding = (-len(ids)) % sequence_length
    ids.extend([tokenizer.eos_id] * padding)
    typecode = "H" if dtype == "uint16" else "I"
    if ids.typecode != typecode:
        ids = array.array(typecode, ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    if sys.byteorder != "little":
        ids.byteswap()
    with output.open("wb") as handle:
        ids.tofile(handle)
    metadata = {
        "format": "flat-uint-array",
        "dtype": dtype,
        "byte_order": "little",
        "vocab_size": tokenizer.vocab_size,
        "eos_id": tokenizer.eos_id,
        "tokenizer": tokenizer.spec,
        "tokenizer_backend": tokenizer.backend,
        "tokenizer_revision": tokenizer.revision,
        "sequence_length": sequence_length,
        "sequences": len(ids) // sequence_length,
        "tokens_before_padding": source_tokens,
        "padding_tokens": padding,
        "documents": document_tokens,
        "padding_token": tokenizer.eos_id,
        "notes": "Pack without truncation; final sequence padded with EOS. Mask padding and isolate documents in the training attention mask as needed.",
    }
    atomic_json(output.with_suffix(".json"), metadata)
    return metadata
