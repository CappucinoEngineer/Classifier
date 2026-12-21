"""Single-sequence MiniLM inference with memory-mapped Hugging Face weights on macOS."""
import json
import struct

import numpy as np


class MacMiniLM:
    def __init__(self, path):
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if size > 1_000_000:
                raise ValueError("Invalid MiniLM weights header")
            header = json.loads(stream.read(size))
        buffer = np.memmap(path, dtype="u1", mode="r")
        self.weights = {
            key: np.ndarray(meta["shape"], "<f4", buffer, 8 + size + meta["data_offsets"][0])
            for key, meta in header.items() if meta.get("dtype") == "F32"
        }

    def norm(self, x, key):
        x -= x.mean(axis=-1, keepdims=True)
        x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None] / x.shape[1] + 1e-12)
        x *= self.weights[key + ".weight"]
        x += self.weights[key + ".bias"]
        return x

    def dense(self, x, key):
        y = x @ self.weights[key + ".weight"].T
        y += self.weights[key + ".bias"]
        return y

    def forward(self, ids):
        count = len(ids)
        x = self.weights["embeddings.word_embeddings.weight"][ids]
        x += self.weights["embeddings.position_embeddings.weight"][:count]
        x += self.weights["embeddings.token_type_embeddings.weight"][0]
        x = self.norm(x, "embeddings.LayerNorm")
        for layer in range(6):
            key = f"encoder.layer.{layer}."
            query, keys, values = (
                self.dense(x, key + "attention.self." + component)
                .reshape(count, 12, 32).transpose(1, 0, 2)
                for component in ("query", "key", "value")
            )
            attention = query @ keys.transpose(0, 2, 1)
            attention *= 32 ** -0.5
            attention -= attention.max(axis=-1, keepdims=True)
            np.exp(attention, out=attention)
            attention /= attention.sum(axis=-1, keepdims=True)
            context = (attention @ values).transpose(1, 0, 2).reshape(count, 384)
            del attention
            x += self.dense(context, key + "attention.output.dense")
            x = self.norm(x, key + "attention.output.LayerNorm")
            hidden = self.dense(x, key + "intermediate.dense")
            # Standard tanh approximation to the BERT GELU activation.
            gelu = hidden * hidden
            gelu *= 0.044715
            gelu += 1
            gelu *= hidden
            gelu *= 0.7978845608
            np.tanh(gelu, out=gelu)
            gelu += 1
            gelu *= 0.5
            hidden *= gelu
            x += self.dense(hidden, key + "output.dense")
            x = self.norm(x, key + "output.LayerNorm")
        return x
