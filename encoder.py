"""Local inference. Keep only one set of weights resident in each process."""
import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from tokenizers import Tokenizer
from tools.fetch import VARIANT


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


class Encoder:
    def __init__(self, model="minilm"):
        self.model = model
        base = ROOT / "models" / model
        if not (base / "tokenizer.json").exists():
            raise FileNotFoundError(f"First run python3 tools/fetch.py {model}")
        self.tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        if model == "potion":
            # Read the single uncompressed F32 tensor without a torch runtime.
            weights = base / "model.safetensors"
            with weights.open("rb") as f:
                size, = struct.unpack("<Q", f.read(8))
                if size > 65536:
                    raise ValueError("Invalid tensor header")
                meta = json.loads(f.read(size))["embeddings"]
            if meta != {"dtype": "F32", "shape": [29528, 64], "data_offsets": [0, 7559168]}:
                raise ValueError("Unexpected Potion weights")
            self.weights = np.memmap(weights, dtype="<f4", mode="r", offset=size+8,
                                     shape=tuple(meta["shape"]))
            self.dim = 64
        elif model == "minilm" and os.environ.get("MINILM_BACKEND", "onnx") == "mac":
            if sys.platform != "darwin":
                raise ValueError("The mac MiniLM backend requires macOS")
            from minilm_numpy import MacMiniLM
            self.native = MacMiniLM(base / "model.safetensors")
            self.dim = 384
        elif model == "minilm":
            if os.environ.get("MINILM_BACKEND", "onnx") != "onnx":
                raise ValueError("MINILM_BACKEND must be onnx or mac")
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
            self.session = ort.InferenceSession(str(base / VARIANT), opts,
                                                providers=["CPUExecutionProvider"])
            self.dim = 384
        else:
            raise ValueError(f"Unsupported model: {model}")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def vector(self, ids):
        if not ids:
            return np.zeros(self.dim, dtype=np.float32)
        if self.model == "potion":
            return normalized(self.weights[ids].mean(axis=0))
        # 254 payload tokens + CLS/SEP. Count each position once in overlap.
        total = np.zeros(self.dim, dtype=np.float32)
        for start in range(0, len(ids), 222):
            chunk = ids[start:start+254]
            arr = np.array([[101, *chunk, 102]], dtype=np.int64)
            if hasattr(self, "native"):
                states = self.native.forward(arr[0])
            else:
                out, = self.session.run(["last_hidden_state"], {
                    "input_ids": arr, "attention_mask": np.ones_like(arr),
                    "token_type_ids": np.zeros_like(arr)})
                states = out[0]
            final = start + len(chunk) == len(ids)
            total += states[0 if start == 0 else 33:None if final else -1].sum(axis=0)
            if final:
                break
        return normalized(total)

    def encode(self, texts):
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([self.vector(self.tokens(s)) for s in texts])
