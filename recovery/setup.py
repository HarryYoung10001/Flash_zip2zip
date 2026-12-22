"""Fetch the approved bibliography and pinned training sources, without changing inference."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

ROOT = Path("data/recovery")
OFFICIAL = ROOT / "official"
REVISION = "e4125ad10b51419104cf648998aec0640f520560"
UPSTREAM = "https://github.com/epfl-dlab/zip2zip-plus-plus.git"
LOCK = json.loads(Path(__file__).with_name("experiment.lock.json").read_text())
HASHES = {
    "lora": "14c082f0ad147b0b2fc0973cfefb43e7650a1bd6d4edce4cbfe6f2a054875636",
    "data": "5eee4b6f09da972036cc121ccd0af2dea889cd82de0d769119763071f862da5e",
}
PAPERS = {
    "2610.13605v1": "zip2zip-pp",
    "2404.07965": "rho-1",
    "2402.04333": "less",
    "2410.24198": "selfcodealign",
    "2604.26355": "shorthand-for-thought",
    "2311.03079": "cogvlm",
    "2512.19219": "image-lora",
    "2610.05800": "u-lora",
    "2510.02312": "kava",
    "2607.22334": "byte-prefix-marginalization",
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_models():
    from quality.evaluation import PHI
    from runtime.request_state_setup import DEFAULT_MODEL_DIR

    for name, record in LOCK["models"].items():
        folder = PHI if name.startswith("microsoft/") else DEFAULT_MODEL_DIR
        for file, expected in record["files"].items():
            if sha256(folder / file) != expected:
                raise ValueError(f"{name} snapshot mismatch: {file}")


@cache
def core(name):
    # These two modules are standalone. Avoid importing the CUDA-13/TorchTitan
    # runtime via zip2zip_core.__init__ on CUDA 12.4.
    path = OFFICIAL / "src/zip2zip_core" / f"{name}.py"
    if not path.is_file() or sha256(path) != HASHES[name]:
        raise RuntimeError(f"Missing or changed {path}. Run python -m recovery.setup")
    spec = importlib.util.spec_from_file_location("recovery_upstream_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paper(item):
    from pypdf import PdfReader

    arxiv, title = item
    path = Path("papers/recovery") / f"{arxiv}-{title}.pdf"
    url = f"https://arxiv.org/pdf/{arxiv}"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", "--max-time", "120", url, "-o", str(tmp)], check=True
        )
        PdfReader(tmp)
        tmp.replace(path)
    doc = PdfReader(path)
    if sha256(path) != LOCK["bibliography"][url]:
        raise ValueError(f"Paper version changed: {url}")
    return {
        "url": url,
        "path": str(path),
        "pages": len(doc.pages),
        "title": doc.metadata.title,
        "sha256": sha256(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", action="store_true")
    parser.add_argument("--models", action="store_true", help="Check local model files against the lock")
    args = parser.parse_args()
    if not OFFICIAL.exists():
        OFFICIAL.mkdir(parents=True)
        subprocess.run(["git", "init", str(OFFICIAL)], check=True)
    git = ["git", "-C", str(OFFICIAL)]
    if subprocess.run(
        git + ["rev-parse", "--verify", "-q", "HEAD"], check=False, capture_output=True
    ).returncode:
        subprocess.run(git + ["fetch", "--depth=1", UPSTREAM, REVISION], check=True)
        subprocess.run(git + ["checkout", "--detach", REVISION], check=True)
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Unexpected official checkout")
    for name in HASHES:
        core(name)
    if args.models:
        verify_models()
    if args.papers:
        dest = Path("papers/recovery")
        dest.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(5) as pool:
            rows = list(pool.map(paper, PAPERS.items()))
        (dest / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
