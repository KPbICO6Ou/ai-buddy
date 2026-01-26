#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download a Hugging Face repo snapshot using token from .env or CLI arg.
Install dependencies:
  pip install huggingface_hub python-dotenv
Usage:
  python3 hf_download.py --repo-id org/model --out-dir ~/models/euryale
  python3 hf_download.py --repo-id org/model --out-dir ~/models/euryale --token hf_xxx
"""

from __future__ import annotations

import argparse
import logging
import urllib3
import os
import sys
from pathlib import Path
from typing import Optional
from huggingface_hub import snapshot_download

LOGGING = {
    "handlers": [
        logging.StreamHandler(),
        # logging.FileHandler(filename='app.log', mode='a', encoding='utf-8'),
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
    def load_dotenv(_=None):
        pass
load_dotenv(override=True)

HF_TOKEN = os.getenv("HF_TOKEN")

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


def download_repo(
        repo_id: str,
        out_dir: Path,
        token: Optional[str],
        revision: Optional[str]
) -> Path:
    """
    Download repository snapshot into out_dir.
    Returns the resolved local path.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token,
        local_dir=str(out_dir),
    )
    return Path(local_path).resolve()


def main(argv: list[str]) -> int:
    args = argparse.ArgumentParser(description="Download a model/repo from Hugging Face with token from .env or CLI.")
    args.add_argument(
        "repo_id",
        help="Hugging Face repo id, e.g. 'meta-llama/Llama-2-7b-hf'"
    )
    args.add_argument(
        "-o", "--out",
        dest="out_path",
        default=None,
        help="Where to place the downloaded repo snapshot (local_dir). "
             "Default: HF_HOME/<repo_name>"
    )
    args.add_argument("--revision", default=None, help="Optional git revision/branch/tag/commit.")
    args.add_argument("--token", default=None, help="Optional HF token. If omitted, uses HF_TOKEN from .env/env.")
    args.add_argument("--env-file", default=None, help="Optional path to .env (default: load from current dir).")

    args = args.parse_args(argv)

    token = args.token or os.getenv("HF_TOKEN")
    if not token:
        logger.error("ERROR: HF token not found. Provide --token or set HF_TOKEN in .env")
        return 2

    repo_name = args.repo_id.rstrip("/").split("/")[-1]

    if args.out_path:
        out_dir = Path(args.out_path).expanduser().resolve()
    else:
        # HF_HOME must exist in your script earlier (and dirs created)
        out_dir = (Path(HF_HOME).expanduser().resolve() / repo_name)

    try:
        path = download_repo(
            repo_id=args.repo_id,
            revision=args.revision,
            out_dir=out_dir,
            token=token,
        )
    except Exception as exc:
        import traceback
        logger.error(f'{type(exc).__name__} {str(exc)}\n{traceback.format_exc()}')
        return 2

    logger.info(f"OK: downloaded to: {path}")
    logger.info(f"HF_HOME={Path(HF_HOME).expanduser().resolve()}")
    logger.info(f"HUGGINGFACE_HUB_CACHE={Path(HUGGINGFACE_HUB_CACHE).expanduser().resolve()}")
    logger.info(f"TRANSFORMERS_CACHE={Path(TRANSFORMERS_CACHE).expanduser().resolve()}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))