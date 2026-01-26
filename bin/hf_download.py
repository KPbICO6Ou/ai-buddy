#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Usage:
  python3 hf.py username/repo
  python3 hf.py username/repo list
  python3 hf.py username/repo all
  python3 hf.py username/repo Q4_K_M

Notes:
  If the second argument is omitted, the script prints available gguf quantizations/files (same as list).
  The second argument must not end with '/'.

Env:
  HF_TOKEN must be set (or in .env)
  Optional: HF_OUT_DIR to override output directory

Deps:
  pip install huggingface_hub python-dotenv
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any

import urllib3
from huggingface_hub import HfApi, snapshot_download

LOGGING = {
    "handlers": [
        logging.StreamHandler(),
    ],
    "format": "%(asctime)s.%(msecs)03d [%(levelname)s]: (%(name)s.%(funcName)s) %(message)s",
    "level": logging.INFO,
    "datefmt": "%Y-%m-%d %H:%M:%S",
}
logging.basicConfig(**LOGGING)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(_=None, override: bool = True):
        return None

# load .env (if present)
load_dotenv(override=True)

HF_HOME = os.getenv("HF_HOME", ".cache/huggingface")
HUGGINGFACE_HUB_CACHE = os.getenv("HUGGINGFACE_HUB_CACHE", ".cache/huggingface/hub")
TRANSFORMERS_CACHE = os.getenv("TRANSFORMERS_CACHE", ".cache/huggingface/transformers")

# apply env explicitly (important when paths are relative)
os.environ["HF_HOME"] = HF_HOME
os.environ["HUGGINGFACE_HUB_CACHE"] = HUGGINGFACE_HUB_CACHE
os.environ["TRANSFORMERS_CACHE"] = TRANSFORMERS_CACHE

# create cache dirs if missing
Path(HF_HOME).expanduser().resolve().mkdir(parents=True, exist_ok=True)
Path(HUGGINGFACE_HUB_CACHE).expanduser().resolve().mkdir(parents=True, exist_ok=True)
Path(TRANSFORMERS_CACHE).expanduser().resolve().mkdir(parents=True, exist_ok=True)

# Matches: Q4_K_M, Q5_0, Q3_K_S, IQ4_XS, IQ2, etc.
QUANT_RE = re.compile(r"(?i)\b(IQ\d+_[A-Z0-9_]+|IQ\d+|Q\d+_[A-Z0-9_]+|Q\d+)\b")


def human_size(num_bytes: Optional[int]) -> str:
    if num_bytes is None:
        return "?"
    n = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def extract_quant(filename: str) -> Optional[str]:
    last = None
    for m in QUANT_RE.finditer(filename):
        last = m.group(1)
    return last.upper() if last else None


def build_api(token: Optional[str]) -> HfApi:
    return HfApi(token=token)


def list_gguf(repo_id: str, token: str, revision: Optional[str] = None) -> List[Dict[str, Any]]:
    api = build_api(token)
    tree = api.list_repo_tree(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        recursive=True,
    )

    out: List[Dict[str, Any]] = []
    for entry in tree:
        path = getattr(entry, "path", None)
        if not path or not path.lower().endswith(".gguf"):
            continue
        size = getattr(entry, "size", None)
        name = Path(path).name
        out.append(
            {
                "path": path,
                "name": name,
                "size": size,
                "quant": extract_quant(name),
            }
        )

    out.sort(key=lambda x: ((x["quant"] or ""), x["path"]))
    return out


def print_list(items: List[Dict[str, Any]]) -> None:
    if not items:
        print("GGUF files not found")
        return

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        q = it["quant"] or "UNKNOWN"
        groups.setdefault(q, []).append(it)

    print("Available GGUF files:")
    for q in sorted(groups.keys()):
        print(f"\n{q}")
        for it in groups[q]:
            print(f"  {it['path']}  ({human_size(it['size'])})")


def resolve_out_dir(repo_id: str) -> Path:
    env_out = os.getenv("HF_OUT_DIR")
    repo_name = repo_id.rstrip("/").split("/")[-1]
    if env_out:
        return Path(env_out).expanduser().resolve()
    return (Path.cwd() / "models" / repo_name).resolve()


def choose_one(items: List[Dict[str, Any]], selector: str) -> Dict[str, Any]:
    sel = selector.strip()

    if sel.endswith("/"):
        raise ValueError("Second argument must not end with '/'")

    sel_u = sel.upper()

    if sel.lower().endswith(".gguf"):
        for it in items:
            if it["name"] == sel or it["path"] == sel:
                return it
        raise ValueError(f"GGUF file not found: {selector}")

    strict = [it for it in items if (it["quant"] or "").upper() == sel_u]
    matches = strict if strict else [it for it in items if sel_u in it["name"].upper()]

    if not matches:
        raise ValueError(f"No matches for: {selector}. Use 'list' to see options.")

    if len(matches) > 1:
        lines = "\n".join(f"  {m['path']} ({human_size(m['size'])})" for m in matches)
        raise ValueError(
            "Multiple matches found. "
            "Pass exact gguf filename as second argument.\n"
            f"Matches:\n{lines}"
        )

    return matches[0]


def download_all(repo_id: str, out_dir: Path, token: Optional[str], revision: Optional[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token,
        local_dir=str(out_dir),
    )
    return Path(local_path).resolve()


def download_one(repo_id: str, token: str, gguf_repo_path: str, out_dir: Path, revision: Optional[str] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        token=token,
        local_dir=str(out_dir),
        allow_patterns=[gguf_repo_path],
    )
    return Path(local_path).resolve()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HF GGUF helper")
    p.add_argument("repo_id", help="Hugging Face repo id, e.g. username/repo")
    p.add_argument(
        "selector",
        nargs="?",
        default="list",
        help="list | all | quant (Q4_K_M) | exact .gguf filename",
    )
    p.add_argument("-o", "--out", dest="out_path", default=None, help="Output dir")
    p.add_argument("--revision", default=None, help="Optional revision")
    p.add_argument("--token", default=None, help="Optional HF token")
    p.add_argument("--env-file", default=None, help="Optional path to .env")
    return p


def main(argv: List[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.env_file:
        load_dotenv(args.env_file, override=True)

    token = args.token or os.getenv("HF_TOKEN")
    if not token:
        logger.error("HF_TOKEN is not set")
        return 2

    selector = (args.selector or "list").strip()

    out_dir = Path(args.out_path).expanduser().resolve() if args.out_path else resolve_out_dir(args.repo_id)

    try:
        items = list_gguf(args.repo_id, token=token, revision=args.revision)

        if selector == "" or selector.lower() == "list":
            print_list(items)
            return 0

        if selector.endswith("/"):
            raise ValueError("Second argument must not end with '/'")

        if selector.lower() == "all":
            path = download_all(args.repo_id, out_dir=out_dir, token=token, revision=args.revision)
            logger.info(f"Done. Output: {path}")
            return 0

        chosen = choose_one(items, selector)
        logger.info(f"Selected: {chosen['path']} ({human_size(chosen['size'])})")
        path = download_one(
            repo_id=args.repo_id,
            token=token,
            gguf_repo_path=chosen["path"],
            out_dir=out_dir,
            revision=args.revision,
        )
        logger.info(f"Done. Output: {path}")
        return 0

    except Exception as e:
        logger.error(f"{type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
