#!/usr/bin/env python3
"""
Export trained PyTorch palmistry flop-equity checkpoints (.pt) into compact
self-describing .pmw (Palmistry Model Weights) binaries for the standalone
C++/NEON inference engine (ml/flop_equity_eval.hpp).

Performs two lossless mathematical fusions at export time:
  1. Folds feature standardization (x - mean) * inv_std into stem.weight & stem.bias.
  2. Folds CardSlotEmbed (card_emb + rank_emb + suit_emb) into a single [364, W] table.

Supports quant modes: fp32 (0), fp16 (1), int8 per-row symmetric (2).
"""

import argparse
import os
import struct
import numpy as np
import torch

MODE_STR_TO_ID = {
    "raw": 0,
    "compact": 1,
    "compact_t1": 2,
    "static": 3,
    "full": 4,
    "cards": 5,
    "micro44_t1": 6,
}


def write_matrix(f, arr: np.ndarray, quant: int):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if quant == 0:  # fp32
        f.write(arr.tobytes())
    elif quant == 1:  # fp16
        f.write(arr.astype(np.float16).tobytes())
    elif quant == 2:  # per-row symmetric int8 + fp16 scales
        scales = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True), 1e-8) / 127.0
        q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
        f.write(scales.reshape(-1).astype(np.float16).tobytes())
        f.write(q.tobytes())
    else:
        raise ValueError(f"Unknown quant: {quant}")


def fuse_card_slot_embed(sd: dict) -> np.ndarray:
    """Fold card_emb[364,W] + rank_emb[91,W] + suit_emb[28,W] -> fused[364,W]."""
    if "card_table.weight" in sd:
        return sd["card_table.weight"].float().cpu().numpy()
    ce = sd["card_emb.card_emb.weight"].float().cpu().numpy()
    re = sd["card_emb.rank_emb.weight"].float().cpu().numpy()
    se = sd["card_emb.suit_emb.weight"].float().cpu().numpy()
    W = ce.shape[1]
    fused = np.empty((7 * 52, W), dtype=np.float32)
    for slot in range(7):
        for c in range(52):
            r = c % 13
            s = c // 13
            fused[slot * 52 + c] = ce[slot * 52 + c] + re[slot * 13 + r] + se[slot * 4 + s]
    return fused


def export_checkpoint(pt_path: str, out_path: str, quant: int = 1, use_int8_src: bool = False):
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    if use_int8_src and "state_dict_int8_src" in ck:
        sd = ck["state_dict_int8_src"]
    elif "state_dict_fp32" in ck:
        sd = ck["state_dict_fp32"]
    else:
        sd = ck["state_dict"]

    spec = ck.get("spec") or ck.get("args")
    mode_str = spec["mode"]
    micro44_idx = ck.get("micro44_idx", None)
    if micro44_idx is not None:
        mode_str = "micro44_t1"
        micro44_idx = np.asarray(micro44_idx, dtype=np.uint16)

    mode_id = MODE_STR_TO_ID[mode_str]
    has_cards = int(("card_table.weight" in sd) or ("card_emb.card_emb.weight" in sd))
    has_stem = ("stem.weight" in sd)

    # Infer width, depth, hidden
    depth = 0
    while f"blocks.{depth}.norm.weight" in sd:
        depth += 1
    assert depth > 0, f"No SwiGLU blocks found in {pt_path}"
    width = int(sd["blocks.0.norm.weight"].shape[0])
    hidden = int(sd["blocks.0.w_down.weight"].shape[1])
    d_in = int(sd["stem.weight"].shape[1]) if has_stem else 0
    shifted = int(ck.get("shifted", True))

    # Fuse standardization into stem
    stem_w = None
    stem_b = np.zeros(width, dtype=np.float32)
    if "bias0" in sd:
        stem_b += sd["bias0"].float().cpu().numpy()
    if has_stem:
        W = sd["stem.weight"].float().cpu().numpy()  # [width, d_in]
        b = sd["stem.bias"].float().cpu().numpy()    # [width]
        mean = ck.get("mean", None)
        inv_std = ck.get("inv_std", None)
        if mean is not None and inv_std is not None:
            m = mean.reshape(-1).astype(np.float32)
            s = inv_std.reshape(-1).astype(np.float32)
            if micro44_idx is not None:
                m = m[micro44_idx]
                s = s[micro44_idx]
            W_fused = W * s[None, :]
            b_fused = b - W_fused @ m
            stem_w = W_fused
            stem_b += b_fused
        else:
            stem_w = W
            stem_b += b

    card_table = fuse_card_slot_embed(sd) if has_cards else None

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        header = struct.pack(
            "<4s9I",
            b"PMW1", mode_id, quant, d_in, width, depth, hidden, has_cards, shifted, 0
        )
        f.write(header)
        if mode_id == 6:
            f.write(micro44_idx.tobytes())
        if has_cards:
            write_matrix(f, card_table, quant)
        if d_in > 0:
            write_matrix(f, stem_w, quant)
        f.write(np.ascontiguousarray(stem_b, dtype=np.float32).tobytes())
        for l in range(depth):
            nw = sd[f"blocks.{l}.norm.weight"].float().cpu().numpy()
            wgu = sd[f"blocks.{l}.w_gate_up.weight"].float().cpu().numpy()
            wdn = sd[f"blocks.{l}.w_down.weight"].float().cpu().numpy()
            f.write(np.ascontiguousarray(nw, dtype=np.float32).tobytes())
            write_matrix(f, wgu, quant)
            write_matrix(f, wdn, quant)
        fnw = sd["norm.weight"].float().cpu().numpy()
        hw = sd["head.weight"].float().cpu().numpy().reshape(-1)
        hb = sd["head.bias"].float().cpu().numpy().reshape(-1)
        f.write(np.ascontiguousarray(fnw, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(hw, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(hb, dtype=np.float32).tobytes())

    fsize = os.path.getsize(out_path)
    qname = {0: "fp32", 1: "fp16", 2: "int8"}[quant]
    print(f"Exported {os.path.basename(out_path):30s} | mode={mode_str:10s} W={width:3d} L={depth} H={hidden:4d} "
          f"cards={has_cards} q={qname} | {fsize:9,d} B ({fsize/1024:.2f} KB)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--quant", type=int, default=1, choices=[0, 1, 2])
    p.add_argument("--use_int8_src", action="store_true")
    args = p.parse_args()
    export_checkpoint(args.pt, args.out, args.quant, args.use_int8_src)


if __name__ == "__main__":
    main()
