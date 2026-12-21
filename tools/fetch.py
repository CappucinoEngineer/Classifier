"""Fetch only public, checksum-pinned assets. Never replace a local file."""
import argparse
import hashlib
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POTION = "https://huggingface.co/minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da/"
MINI = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
RAW = "https://raw.githubusercontent.com/"
ARM = platform.machine().lower() in ("arm64", "aarch64")
VARIANT = "model_qint8_arm64.onnx" if ARM else "model_quint8_avx2.onnx"
ASSETS = {
    "potion": [
        ("models/potion/tokenizer.json", POTION+"tokenizer.json", "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50"),
        ("models/potion/model.safetensors", POTION+"model.safetensors", "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8"),
    ],
    "minilm": [
        ("models/minilm/tokenizer.json", MINI+"tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        ("models/minilm/"+VARIANT, MINI+"onnx/"+VARIANT,
         "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474" if ARM else
         "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21")
    ],
    "minilm-mac": [
        ("models/minilm/tokenizer.json", MINI+"tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        ("models/minilm/model.safetensors", MINI+"model.safetensors", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"),
    ],
    "data": [
        ("data/clinc.json", RAW+"clinc/oos-eval/master/data/data_full.json", "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"),
        ("data/bank.csv", RAW+"PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
        ("data/xstest.csv", RAW+"paul-rottger/exaggerated-safety/main/xstest_prompts.csv", "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"),
    ],
}


def fetch(group):
    for name, url, digest in ASSETS[group]:
        target = ROOT / name
        existing = target.exists()
        content = target.read_bytes() if existing else subprocess.check_output(
            ["curl", "--proto", "=https", "-fsSL", "--retry", "2", "--max-time", "120", url])
        if hashlib.sha256(content).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch for {name}. No file written.")
        if not existing:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(content)
        print(f"Verified {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=ASSETS)
    for group in p.parse_args().groups:
        fetch(group)
