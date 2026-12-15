#!/usr/bin/env python3
"""
smartLLM Sharding & Manifest Generator (Fase 1)
-----------------------------------------------
Produces 128-byte aligned `.safetensors` shards and `shard_index.json` manifests
using Python 3 standard library only (zero external runtime dependencies).

Subcommands:
  generate-dummy  Create a synthetic Mini-MoE checkpoint for fast offline tests.
  shard-hf        Stream and shard an existing HuggingFace `.safetensors` directory.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


MIN_ALIGNMENT = 128

DTYPE_ITEMSIZE = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def align_up(value: int, alignment: int) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def pad_bytes_to_alignment(data: bytes, alignment: int) -> bytes:
    target = align_up(max(len(data), alignment), alignment)
    if len(data) == target:
        return data
    return data + b"\x00" * (target - len(data))


def write_aligned_safetensors(
    out_path: Path,
    tensors: List[Tuple[str, str, List[int], bytes]],
    alignment: int = MIN_ALIGNMENT,
) -> Dict[str, Tuple[int, int]]:
    """
    Write tensors into a valid HuggingFace `.safetensors` file where both the
    data region start and every individual tensor span are multiples of `alignment`.
    Returns {tensor_name: (absolute_byte_offset, byte_len)}.
    """
    if alignment < MIN_ALIGNMENT or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment ({alignment}) must be a power of two >= {MIN_ALIGNMENT}")

    header: Dict[str, dict] = {}
    padded_payloads: List[Tuple[str, bytes, int, int]] = []
    cursor = 0

    for name, dtype, shape, raw_payload in tensors:
        payload = pad_bytes_to_alignment(raw_payload, alignment)
        start = cursor
        end = cursor + len(payload)
        cursor = end
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
        }
        padded_payloads.append((name, payload, start, len(payload)))

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    unpadded_start = 8 + len(header_bytes)
    rem = unpadded_start % alignment
    if rem != 0:
        header_bytes += b" " * (alignment - rem)

    data_start = 8 + len(header_bytes)
    assert data_start % alignment == 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for _, payload, _, _ in padded_payloads:
            fh.write(payload)

    return {
        name: (data_start + rel_start, byte_len)
        for name, _, rel_start, byte_len in padded_payloads
    }


def read_safetensors_header(path: Path) -> Tuple[int, dict]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
        header = json.loads(header_bytes.decode("utf-8"))
        return 8 + header_len, header


def classify_tensor(name: str, arch: str) -> Tuple[int, Optional[int], str, str, str]:
    """
    Classify a HuggingFace tensor name into `(layer_id, expert_id, kind, tier_hint, shard_id)`.
    """
    if "embed_tokens" in name or "wte" in name:
        return (0, None, "embedding", "tier0_pinned_vram", "L00_EMB")
    if "lm_head" in name:
        return (0, None, "lm_head", "tier0_pinned_vram", "L00_HEAD")

    layer_match = LAYER_RE.search(name)
    layer_id = int(layer_match.group(1)) if layer_match else 0

    if arch == "dense":
        return (
            layer_id,
            None,
            "dense_layer",
            "tier0_pinned_vram",
            f"L{layer_id:02d}_DENSE",
        )

    expert_match = EXPERT_RE.search(name)
    if expert_match is not None:
        expert_id = int(expert_match.group(1))
        return (
            layer_id,
            expert_id,
            "routed_expert",
            "tier1_dynamic_vram",
            f"L{layer_id:02d}_E{expert_id:03d}",
        )

    if "shared_expert" in name:
        return (
            layer_id,
            None,
            "shared_expert",
            "tier0_pinned_vram",
            f"L{layer_id:02d}_SEXP",
        )
    if ".mlp.gate." in name or ".block_sparse_moe.gate." in name or ".router." in name:
        return (
            layer_id,
            None,
            "router",
            "tier0_pinned_vram",
            f"L{layer_id:02d}_RTR",
        )
    if "norm" in name:
        return (
            layer_id,
            None,
            "norm",
            "tier0_pinned_vram",
            f"L{layer_id:02d}_NORM",
        )

    return (
        layer_id,
        None,
        "attention",
        "tier0_pinned_vram",
        f"L{layer_id:02d}_ATTN",
    )


def map_quant_format(dtype: str) -> str:
    upper = dtype.upper()
    if upper == "F32":
        return "fp32"
    if upper == "F16":
        return "fp16"
    if upper == "BF16":
        return "bf16"
    if upper.startswith("F8"):
        return "fp8"
    return "w4a16"


def cmd_generate_dummy(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alignment = args.alignment
    tensor_bytes = align_up(max(args.hidden_dim * 64, alignment), alignment)

    shards = []
    num_elems = tensor_bytes // 2

    for layer in range(args.layers):
        attn_file = f"layer_{layer:02d}_attn.safetensors"
        attn_tname = f"model.layers.{layer}.self_attn.qkv_proj.weight"
        rtr_tname = f"model.layers.{layer}.mlp.gate.weight"

        attn_payload = bytes([((layer * 17 + 1) & 0xFF)] * tensor_bytes)
        rtr_payload = bytes([((layer * 31 + 3) & 0xFF)] * tensor_bytes)

        attn_ranges = write_aligned_safetensors(
            out_dir / attn_file,
            [
                (attn_tname, "F16", [1, num_elems], attn_payload),
                (rtr_tname, "F16", [1, num_elems], rtr_payload),
            ],
            alignment=alignment,
        )

        off, blen = attn_ranges[attn_tname]
        shards.append(
            {
                "id": f"L{layer:02d}_ATTN",
                "layer_id": layer,
                "expert_id": None,
                "kind": "attention",
                "tier_hint": "tier0_pinned_vram",
                "file": attn_file,
                "tensor_names": [attn_tname],
                "byte_offset": off,
                "byte_len": blen,
                "quant": "fp16",
                "group_size": None,
            }
        )

        off, blen = attn_ranges[rtr_tname]
        shards.append(
            {
                "id": f"L{layer:02d}_RTR",
                "layer_id": layer,
                "expert_id": None,
                "kind": "router",
                "tier_hint": "tier0_pinned_vram",
                "file": attn_file,
                "tensor_names": [rtr_tname],
                "byte_offset": off,
                "byte_len": blen,
                "quant": "fp16",
                "group_size": None,
            }
        )

        exp_file = f"layer_{layer:02d}_experts.safetensors"
        exp_tensors = []
        for eid in range(args.experts):
            tname = f"model.layers.{layer}.mlp.experts.{eid}.weight"
            seed = ((layer * 37) ^ (eid * 13)) & 0xFF
            payload = bytes((seed + (i & 0xFF)) & 0xFF for i in range(tensor_bytes))
            exp_tensors.append((tname, "U8", [1, tensor_bytes], payload))

        exp_ranges = write_aligned_safetensors(
            out_dir / exp_file,
            exp_tensors,
            alignment=alignment,
        )

        for eid in range(args.experts):
            tname = f"model.layers.{layer}.mlp.experts.{eid}.weight"
            off, blen = exp_ranges[tname]
            shards.append(
                {
                    "id": f"L{layer:02d}_E{eid:03d}",
                    "layer_id": layer,
                    "expert_id": eid,
                    "kind": "routed_expert",
                    "tier_hint": "tier1_dynamic_vram",
                    "file": exp_file,
                    "tensor_names": [tname],
                    "byte_offset": off,
                    "byte_len": blen,
                    "quant": "w4a16",
                    "group_size": 128,
                }
            )

    manifest = {
        "format_version": 1,
        "model_name": "dummy-mini-moe",
        "arch": "moe",
        "num_layers": args.layers,
        "num_experts": args.experts,
        "num_experts_per_tok": args.experts_per_tok,
        "alignment_bytes": alignment,
        "shards": shards,
    }

    manifest_path = out_dir / "shard_index.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated dummy Mini-MoE manifest: {manifest_path} ({len(shards)} shards)")
    return 0


def iter_input_safetensors(input_dir: Path) -> Iterable[Path]:
    index_file = input_dir / "model.safetensors.index.json"
    if index_file.exists():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        files = sorted(set(idx.get("weight_map", {}).values()))
        for f in files:
            yield input_dir / f
        return

    single = input_dir / "model.safetensors"
    if single.exists():
        yield single
        return

    found = sorted(
        f
        for f in input_dir.glob("*.safetensors")
        if not (f.name.startswith("layer_") and (f.name.endswith("_core.safetensors") or f.name.endswith("_experts.safetensors")))
    )
    if not found:
        raise FileNotFoundError(f"No source .safetensors files found in {input_dir}")
    for f in found:
        yield f


def cmd_shard_hf(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alignment = args.alignment

    config_path = input_dir / "config.json"
    hf_cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

    # Auto-detect MoE vs Dense from config.json when requested (or if MoE has 0 experts).
    cfg_experts = int(hf_cfg.get("num_experts", hf_cfg.get("num_local_experts", 0)) or 0)
    resolved_arch = args.arch
    if resolved_arch == "auto":
        resolved_arch = "moe" if cfg_experts > 0 else "dense"

    # Group tensor locations by target shard key so we stream directly from input files.
    grouped_tensors = defaultdict(list)
    shard_meta = {}
    max_layer_seen = 0
    max_expert_seen = -1

    for src_path in iter_input_safetensors(input_dir):
        data_start, header = read_safetensors_header(src_path)
        for tname, info in header.items():
            if tname == "__metadata__":
                continue
            layer_id, expert_id, kind, tier_hint, shard_id = classify_tensor(tname, resolved_arch)
            max_layer_seen = max(max_layer_seen, layer_id)
            if expert_id is not None:
                max_expert_seen = max(max_expert_seen, expert_id)
            rel_start, rel_end = info["data_offsets"]
            grouped_tensors[(layer_id, expert_id, kind)].append(
                (tname, info["dtype"], info["shape"], src_path, data_start + rel_start, rel_end - rel_start)
            )
            shard_meta[(layer_id, expert_id, kind)] = (shard_id, tier_hint)

    shards = []
    # Pack shards into per-layer files: layer_XX_core.safetensors and layer_XX_experts.safetensors.
    file_buckets = defaultdict(list)
    for key, items in sorted(
        grouped_tensors.items(),
        key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1], kv[0][2]),
    ):
        layer_id, expert_id, kind = key
        if kind == "routed_expert":
            out_file = f"layer_{layer_id:02d}_experts.safetensors"
        else:
            out_file = f"layer_{layer_id:02d}_core.safetensors"
        file_buckets[out_file].append((key, items))

    for out_file, bucket in sorted(file_buckets.items()):
        out_path = out_dir / out_file
        header_obj = {}
        payload_specs = []
        cursor = 0

        for key, items in bucket:
            shard_id, tier_hint = shard_meta[key]
            shard_start = cursor
            tensor_names = []
            quant = map_quant_format(items[0][1])

            for tname, dtype, shape, src_path, abs_off, raw_len in items:
                tensor_names.append(tname)
                end = cursor + raw_len
                header_obj[tname] = {
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [cursor, end],
                }
                payload_specs.append((src_path, abs_off, raw_len))
                cursor = end

            # Pad the end of each logical shard group to an alignment boundary inside a dummy padding gap.
            aligned_end = align_up(max(cursor, shard_start + alignment), alignment)
            pad_len = aligned_end - cursor
            if pad_len > 0:
                payload_specs.append((None, 0, pad_len))
                cursor = aligned_end

            layer_id, expert_id, kind = key
            shards.append(
                {
                    "id": shard_id,
                    "layer_id": layer_id,
                    "expert_id": expert_id,
                    "kind": kind,
                    "tier_hint": tier_hint,
                    "file": out_file,
                    "tensor_names": tensor_names,
                    "byte_offset": shard_start,
                    "byte_len": cursor - shard_start,
                    "quant": quant,
                    "group_size": None,
                }
            )

        header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(header_bytes)) % alignment
        if rem != 0:
            header_bytes += b" " * (alignment - rem)
        data_start = 8 + len(header_bytes)

        # Shift shard byte_offsets by data_start.
        for s in shards:
            if s["file"] == out_file:
                s["byte_offset"] += data_start

        with out_path.open("wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(header_bytes)))
            out_fh.write(header_bytes)
            for src_path, abs_off, length in payload_specs:
                if src_path is None:
                    out_fh.write(b"\x00" * length)
                    continue
                with src_path.open("rb") as in_fh:
                    in_fh.seek(abs_off)
                    remaining = length
                    while remaining > 0:
                        chunk = in_fh.read(min(remaining, 8 * 1024 * 1024))
                        if not chunk:
                            raise IOError(f"Unexpected EOF reading {src_path}")
                        out_fh.write(chunk)
                        remaining -= len(chunk)

    num_layers = int(hf_cfg.get("num_hidden_layers", max_layer_seen + 1))
    num_experts = int(
        hf_cfg.get(
            "num_experts",
            hf_cfg.get("num_local_experts", max_expert_seen + 1 if max_expert_seen >= 0 else 0),
        )
        or 0
    )
    if num_experts == 0:
        resolved_arch = "dense"
        experts_per_tok = 0
    else:
        resolved_arch = "moe"
        experts_per_tok = int(hf_cfg.get("num_experts_per_tok", 2) or 2)

    manifest = {
        "format_version": 1,
        "model_name": args.model_name or input_dir.name,
        "arch": resolved_arch,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": experts_per_tok,
        "alignment_bytes": alignment,
        "shards": shards,
    }

    manifest_path = out_dir / "shard_index.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Sharded HF checkpoint -> {manifest_path} ({len(shards)} shards)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="smartLLM Safetensors Sharder & Manifest CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    dummy = sub.add_parser("generate-dummy", help="Generate a synthetic 128-byte aligned Mini-MoE model")
    dummy.add_argument("--out-dir", required=True, help="Output directory for shards and shard_index.json")
    dummy.add_argument("--layers", type=int, default=2)
    dummy.add_argument("--experts", type=int, default=8)
    dummy.add_argument("--experts-per-tok", type=int, default=2)
    dummy.add_argument("--hidden-dim", type=int, default=64)
    dummy.add_argument("--alignment", type=int, default=MIN_ALIGNMENT)
    dummy.set_defaults(func=cmd_generate_dummy)

    hf = sub.add_parser("shard-hf", help="Shard an existing HuggingFace safetensors directory")
    hf.add_argument("--input-dir", required=True)
    hf.add_argument("--out-dir", required=True)
    hf.add_argument("--arch", choices=["auto", "moe", "dense"], default="auto")
    hf.add_argument("--model-name", default=None)
    hf.add_argument("--alignment", type=int, default=MIN_ALIGNMENT)
    hf.set_defaults(func=cmd_shard_hf)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
