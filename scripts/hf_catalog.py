#!/usr/bin/env python3
"""
smartLLM Hugging Face Catalog & Resumable Downloader
----------------------------------------------------
Zero-dependency Python 3 stdlib client for searching Hugging Face Hub models
and streaming `.safetensors` + config/tokenizer files with HTTP Range resume.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


USER_AGENT = "smartLLM/0.1"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def auth_headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    if extra:
        headers.update(extra)
    return headers


def http_get_json(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers=auth_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def should_download_file(rel_path: str) -> bool:
    name = rel_path.rsplit("/", 1)[-1].lower()
    if name.startswith(".") or name in {"readme.md", "license", "license.txt", "notice"}:
        return False
    if name.endswith(".bin") or name.endswith(".pt") or name.endswith(".pth") or name.endswith(".h5"):
        return False
    if name.endswith(".safetensors") or name.endswith(".json") or name.endswith(".model"):
        return True
    if name.startswith("tokenizer") or name.endswith(".txt") or name.endswith(".tiktoken"):
        return True
    return False


def format_params(total_params: int) -> str:
    if total_params <= 0:
        return "?"
    if total_params >= 1_000_000_000:
        return f"{total_params / 1_000_000_000:.1f}B"
    if total_params >= 1_000_000:
        return f"{total_params / 1_000_000:.0f}M"
    return str(total_params)


def estimate_vram_fit(total_params: int, is_moe: bool) -> Tuple[str, str]:
    if total_params <= 0:
        return ("unknown", "Ukuran parameter tidak tersedia di metadata Hugging Face.")
    size_w4_gb = (total_params * 0.55) / 1_000_000_000.0
    if size_w4_gb <= 18.0:
        note = (
            "Cocok untuk laptop 8 GB VRAM + 32 GB RAM (dengan offload MoE/W4A16)."
            if is_moe
            else "Cocok untuk laptop 8 GB VRAM + 32 GB RAM (kuantisasi W4A16)."
        )
        return ("ideal", note)
    if size_w4_gb <= 40.0:
        return ("tight", "Cukup besar; butuh offload intensif RAM + SSD di laptop 8 GB VRAM.")
    return ("too_large", "Terlalu besar untuk laptop 8 GB VRAM / 32 GB RAM.")


def cmd_search(args: argparse.Namespace) -> int:
    query_enc = urllib.parse.quote(args.query.strip())
    url = (
        f"https://huggingface.co/api/models"
        f"?search={query_enc}&filter=safetensors&sort=downloads&direction=-1&limit={args.limit}"
        f"&expand[]=safetensors&expand[]=downloads&expand[]=likes&expand[]=pipeline_tag&expand[]=tags"
    )
    try:
        items = http_get_json(url)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    out: List[Dict[str, object]] = []
    for item in items:
        repo_id = item.get("id") or item.get("modelId")
        if not repo_id:
            continue
        st = item.get("safetensors") or {}
        total_params = int(st.get("total") or 0)
        tags = [str(t).lower() for t in (item.get("tags") or [])]
        is_moe = ("moe" in repo_id.lower()) or any("moe" in t or "mixtral" in t for t in tags)
        size_bf16_gb = round((total_params * 2.0) / 1_000_000_000.0, 1) if total_params > 0 else 0.0
        size_w4_gb = round((total_params * 0.55) / 1_000_000_000.0, 1) if total_params > 0 else 0.0
        vram_fit, fit_note = estimate_vram_fit(total_params, is_moe)

        out.append(
            {
                "id": repo_id,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "pipeline_tag": item.get("pipeline_tag") or "",
                "hf_url": f"https://huggingface.co/{repo_id}",
                "params_label": format_params(total_params),
                "size_bf16_gb": size_bf16_gb,
                "size_w4_gb": size_w4_gb,
                "is_moe": is_moe,
                "vram_fit": vram_fit,
                "fit_note": fit_note,
            }
        )

    print(json.dumps(out, ensure_ascii=False))
    return 0


def emit_event(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def list_repo_files(repo_id: str) -> List[dict]:
    repo_enc = urllib.parse.quote(repo_id, safe="/")
    url = f"https://huggingface.co/api/models/{repo_enc}/tree/main?recursive=true"
    entries = http_get_json(url, timeout=30)
    selected = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        rel_path = entry.get("path") or ""
        if not should_download_file(rel_path):
            continue
        size = int(entry.get("size") or 0)
        selected.append({"path": rel_path, "size": size})
    return selected


def cmd_download(args: argparse.Namespace) -> int:
    repo_id = args.repo.strip()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        files = list_repo_files(repo_id)
        if not files:
            emit_event({"type": "error", "message": f"Tidak ada file safetensors/config di {repo_id}."})
            return 1

        total_bytes = sum(f["size"] for f in files)
        total_files = len(files)
        emit_event(
            {
                "type": "start",
                "repo": repo_id,
                "total_files": total_files,
                "total_bytes": total_bytes,
            }
        )

        # Pre-count already completed bytes for accurate aggregate progress.
        completed_base = 0
        for f in files:
            final_path = out_dir / f["path"]
            part_path = out_dir / (f["path"] + ".part")
            if final_path.exists() and (f["size"] == 0 or final_path.stat().st_size == f["size"]):
                completed_base += final_path.stat().st_size
            elif part_path.exists():
                completed_base += part_path.stat().st_size

        total_done = completed_base
        session_start = time.monotonic()
        session_bytes = 0

        repo_enc = urllib.parse.quote(repo_id, safe="/")
        for idx, f in enumerate(files, start=1):
            rel_path = f["path"]
            expected_size = f["size"]
            final_path = out_dir / rel_path
            part_path = out_dir / (rel_path + ".part")
            final_path.parent.mkdir(parents=True, exist_ok=True)

            if final_path.exists() and (expected_size == 0 or final_path.stat().st_size == expected_size):
                emit_event(
                    {
                        "type": "progress",
                        "file": rel_path,
                        "file_index": idx,
                        "total_files": total_files,
                        "file_done": expected_size,
                        "file_total": expected_size,
                        "total_done": total_done,
                        "total_bytes": total_bytes,
                        "speed_mbps": 0.0,
                    }
                )
                continue

            existing = part_path.stat().st_size if part_path.exists() else 0
            if expected_size > 0 and existing > expected_size:
                existing = 0
                part_path.unlink(missing_ok=True)

            file_enc = urllib.parse.quote(rel_path, safe="/")
            url = f"https://huggingface.co/{repo_enc}/resolve/main/{file_enc}"
            extra_headers = {"Range": f"bytes={existing}-"} if existing > 0 else None

            req = urllib.request.Request(url, headers=auth_headers(extra_headers))
            try:
                resp = urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as http_err:
                if http_err.code == 416 and existing > 0 and existing == expected_size:
                    part_path.replace(final_path)
                    continue
                raise

            with resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing > 0:
                    # Server ignored Range; restart this file from byte 0.
                    total_done = max(0, total_done - existing)
                    existing = 0

                mode = "ab" if (existing > 0 and status == 206) else "wb"
                file_done = existing
                file_total = expected_size
                if file_total == 0:
                    cl = resp.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        file_total = existing + int(cl)

                last_emit = time.monotonic()
                with part_path.open(mode) as fh:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        n = len(chunk)
                        file_done += n
                        total_done += n
                        session_bytes += n

                        now = time.monotonic()
                        if now - last_emit >= 0.25:
                            elapsed = max(now - session_start, 1e-3)
                            speed_mbps = (session_bytes / (1024.0 * 1024.0)) / elapsed
                            emit_event(
                                {
                                    "type": "progress",
                                    "file": rel_path,
                                    "file_index": idx,
                                    "total_files": total_files,
                                    "file_done": file_done,
                                    "file_total": file_total,
                                    "total_done": total_done,
                                    "total_bytes": max(total_bytes, total_done),
                                    "speed_mbps": round(speed_mbps, 2),
                                }
                            )
                            last_emit = now

            part_path.replace(final_path)
            elapsed = max(time.monotonic() - session_start, 1e-3)
            speed_mbps = (session_bytes / (1024.0 * 1024.0)) / elapsed
            emit_event(
                {
                    "type": "progress",
                    "file": rel_path,
                    "file_index": idx,
                    "total_files": total_files,
                    "file_done": file_done,
                    "file_total": max(file_total, file_done),
                    "total_done": total_done,
                    "total_bytes": max(total_bytes, total_done),
                    "speed_mbps": round(speed_mbps, 2),
                }
            )

        emit_event({"type": "done", "repo": repo_id, "out_dir": str(out_dir)})
        return 0
    except urllib.error.HTTPError as http_err:
        if http_err.code in (401, 403):
            emit_event(
                {
                    "type": "error",
                    "message": (
                        f"Model '{repo_id}' terkunci (Gated/Private, HTTP {http_err.code}). "
                        "Buka web Hugging Face untuk menyetujui lisensi & atur env HF_TOKEN, atau pilih model publik."
                    ),
                }
            )
        else:
            emit_event({"type": "error", "message": f"HTTP {http_err.code}: {http_err.reason}"})
        return 1
    except Exception as exc:
        emit_event({"type": "error", "message": str(exc)})
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="smartLLM Hugging Face Catalog & Downloader")
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="Search safetensors models on Hugging Face Hub")
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=12)
    search.set_defaults(func=cmd_search)

    dl = sub.add_parser("download", help="Download a Hugging Face model with resume support")
    dl.add_argument("--repo", required=True)
    dl.add_argument("--out-dir", required=True)
    dl.set_defaults(func=cmd_download)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
