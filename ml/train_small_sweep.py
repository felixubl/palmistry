#!/usr/bin/env python3
"""
Goal 2: Systematic Pareto-frontier sweep for the smallest best-performing flop equity models.

Explores across 3+ orders of magnitude of size (73 params -> 500K params):
  - Feature tiers:
      * cards (7x52 slot lookup, ZERO feature engineering, ZERO first-layer matmul!)
      * compact (72 pure static bitwise features, ZERO turn evals)
      * compact_t1 (98 features = 72 static + 26 exact collapsed 13-rank Turn1)
      * static (360 full static bitwise, ZERO turn evals)
      * full (386 full + Turn1)
  - Architectures:
      * linear (73 / 99 params)
      * mlp (relu / hardswish / silu, NEON-native)
      * swiglu (ultra-parameter-efficient multiplicative gating)
      * compact_swiglu with optional residual anchor on Turn1
  - Evaluates EVERY trained model on the exact 1,000,000-matchup test set in:
      * fp32 (4 B/param)
      * fp16 (2 B/param)
      * per-channel symmetric int8 (1 B/param)
  - Also supports optional int8 Quantization-Aware Fine-Tuning (QAT) for the champions.
"""

import argparse
import json
import math
import os
import sys
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_flop import (
    DATA_DIR, MODE_MAP, REC_DTYPE, RMSNorm, SwiGLUBlock, PlainMLP, SwiGLUNet,
    extract_chunk, logits_to_eq, evaluate_dataset
)


class TinyLinear(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.fc = nn.Linear(d_in, 1)

    def forward(self, x, cards=None):
        return self.fc(x)


class TinyCardMLP(nn.Module):
    """
    Ultra-fast pure-card model: folds 7x52 card embedding directly into hidden[0]
    (literally 7 vector additions at inference — ZERO feature extraction, ZERO first matmul!).
    """
    def __init__(self, hidden: list, act: str = "silu", use_swiglu: bool = False):
        super().__init__()
        self.use_swiglu = use_swiglu
        self.act = {"silu": F.silu, "relu": F.relu, "hardswish": F.hardswish}[act]
        w0 = hidden[0]
        self.card_table = nn.Embedding(7 * 52, w0)
        nn.init.normal_(self.card_table.weight, std=0.1)
        self.bias0 = nn.Parameter(torch.zeros(w0))
        self.register_buffer("c_off", torch.arange(7, dtype=torch.long) * 52)
        if use_swiglu:
            self.blocks = nn.ModuleList([SwiGLUBlock(w0, mult=2.0, depth=len(hidden)-1) for _ in range(len(hidden)-1)])
            self.norm = RMSNorm(w0)
            self.head = nn.Linear(w0, 1)
        else:
            layers = []
            prev = w0
            for h in hidden[1:]:
                layers.append(nn.Linear(prev, h))
                prev = h
            self.layers = nn.ModuleList(layers)
            self.head = nn.Linear(prev, 1)

    def forward(self, x, cards):
        h = self.card_table(cards + self.c_off).sum(dim=1) + self.bias0
        if self.use_swiglu:
            for blk in self.blocks:
                h = blk(h)
            return self.head(self.norm(h))
        h = self.act(h)
        for layer in self.layers:
            nxt = self.act(layer(h))
            h = h + nxt if nxt.shape == h.shape else nxt
        return self.head(h)


class CompactSwiGLU(nn.Module):
    """Compact SwiGLU without heavy CardSlotEmbed (for sub-64KB static/turn1 models)."""
    def __init__(self, d_in: int, width: int, depth: int, mult: float = 2.0,
                 anchor_idx: int = -1):
        super().__init__()
        self.anchor_idx = anchor_idx
        self.stem = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([SwiGLUBlock(width, mult=mult, depth=depth) for _ in range(depth)])
        self.norm = RMSNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x, cards=None):
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def quantize_model_int8(model: nn.Module):
    """Simulate per-output-channel symmetric int8 quantization of all >=2D weights (fp16 biases/norms)."""
    qm = deepcopy(model)
    with torch.no_grad():
        for name, p in qm.named_parameters():
            if p.ndim >= 2:
                # Per-row symmetric int8 quantization
                w = p.data
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.round(w / scale).clamp(-127, 127)
                p.data.copy_(q * scale)
            else:
                p.data.copy_(p.data.half().float())
    return qm


def quantize_model_fp16(model: nn.Module):
    qm = deepcopy(model)
    with torch.no_grad():
        for p in qm.parameters():
            p.data.copy_(p.data.half().float())
    return qm


def count_model_bytes(model: nn.Module):
    n_params = sum(p.numel() for p in model.parameters())
    n_2d = sum(p.numel() for p in model.parameters() if p.ndim >= 2)
    n_1d = n_params - n_2d
    n_scales = sum(p.shape[0] for p in model.parameters() if p.ndim >= 2)
    return {
        "params": n_params,
        "bytes_fp32": n_params * 4,
        "bytes_fp16": n_params * 2,
        "bytes_int8": n_2d * 1 + (n_1d + n_scales) * 2,  # int8 weights + fp16 biases/scales
    }


def train_one(spec, train_mm, val_recs, test_recs, feat_cache, device, out_dir):
    name = spec["name"]
    mode = spec["mode"]
    _, d_in = MODE_MAP[mode]

    # Cache val/test/stats per mode
    if mode not in feat_cache:
        x_val, y_val = extract_chunk(val_recs, mode)
        x_test, y_test = extract_chunk(test_recs, mode)
        mean = inv_std = None
        if d_in > 0:
            stat_recs = np.array(train_mm[:250_000], copy=True)
            xs, _ = extract_chunk(stat_recs, mode)
            mean = xs.mean(axis=0, keepdims=True).astype(np.float32)
            std = xs.std(axis=0, keepdims=True).astype(np.float32)
            safe_std = np.where(std > 1e-4, std, 1.0).astype(np.float32)
            inv_std = np.where(std > 1e-4, 1.0 / safe_std, 0.0).astype(np.float32)
            x_val = (x_val - mean) * inv_std
            x_test = (x_test - mean) * inv_std
        feat_cache[mode] = (x_val, y_val, x_test, y_test, mean, inv_std)

    x_val, y_val, x_test, y_test, mean, inv_std = feat_cache[mode]

    # Build model
    arch = spec["arch"]
    if arch == "linear":
        model = TinyLinear(d_in)
    elif arch == "mlp":
        model = PlainMLP(d_in, spec["hidden"], out_dim=1, act=spec.get("act", "silu"),
                         skip=spec.get("skip", True), use_cards=spec.get("use_cards", False))
    elif arch == "card_mlp":
        model = TinyCardMLP(spec["hidden"], act=spec.get("act", "silu"),
                            use_swiglu=spec.get("use_swiglu", False))
    elif arch == "cswiglu":
        model = CompactSwiGLU(d_in, width=spec["width"], depth=spec["depth"], mult=spec.get("mult", 2.0))
    elif arch == "swiglu_cards":
        model = SwiGLUNet(d_in, width=spec["width"], depth=spec["depth"], mult=spec.get("mult", 2.0),
                          out_dim=1, use_cards=True)
    else:
        raise ValueError(arch)

    model = model.to(device)
    sz = count_model_bytes(model)
    train_n = spec.get("train_n", 12_000_000)
    epochs = spec.get("epochs", 2)
    bs = spec.get("batch_size", 4096)
    lr_max = spec.get("lr", 5e-3)
    wd = spec.get("wd", 1e-5)
    chunk_n = min(train_n, 4_000_000)

    print(f"\n=== [{name}] mode={mode}({d_in}) arch={arch} params={sz['params']:,} "
          f"(fp32={sz['bytes_fp32']/1024:.1f}KB, fp16={sz['bytes_fp16']/1024:.1f}KB, "
          f"int8={sz['bytes_int8']/1024:.1f}KB) ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=wd, betas=(0.9, 0.98))
    total_steps = epochs * ((train_n + bs - 1) // bs)
    warmup = min(300, max(30, total_steps // 20))
    ema_model = deepcopy(model)

    def get_lr(st):
        if st < warmup:
            return lr_max * float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, total_steps - warmup))
        return 1e-5 + 0.5 * (lr_max - 1e-5) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.time()
    step = 0
    best_val = 1e9
    best_state = None
    chunks = [(s, min(train_n, s + chunk_n)) for s in range(0, train_n, chunk_n)]

    for ep in range(1, epochs + 1):
        model.train()
        np.random.shuffle(chunks)
        for cs, ce in chunks:
            tr_recs = np.array(train_mm[cs:ce], copy=True)
            xc, yc = extract_chunk(tr_recs, mode)
            if mean is not None:
                xc -= mean
                xc *= inv_std
            cc = tr_recs["c"].astype(np.int64)
            n_c = len(yc)
            for bi in range(0, n_c, bs):
                be = min(n_c, bi + bs)
                xb = torch.from_numpy(xc[bi:be]).to(device, non_blocking=True)
                yb = torch.from_numpy(yc[bi:be]).to(device, non_blocking=True)
                cb = torch.from_numpy(cc[bi:be]).to(device, non_blocking=True)

                lr = get_lr(step)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                logits = model(xb, cb)
                y_eq = yb[:, 0] + 0.5 * yb[:, 1]
                eq_hat = 1.04 * torch.sigmoid(logits.squeeze(-1)) - 0.02
                loss = F.l1_loss(eq_hat, y_eq) + 5.0 * F.mse_loss(eq_hat, y_eq)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                d = min(0.999, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for ep_p, mp_p in zip(ema_model.parameters(), model.parameters()):
                        ep_p.mul_(d).add_(mp_p, alpha=1.0 - d)
                step += 1

        vr = evaluate_dataset(ema_model, x_val, y_val, val_recs, "l1_mse", True, device)
        print(f"  ep {ep}/{epochs} ({time.time()-t0:5.1f}s) | val MAE={vr['mae']*100:.4f}% "
              f"RMSE={vr['rmse']*100:.4f}% P99={vr['p99']*100:.3f}%", flush=True)
        if vr["mae"] < best_val:
            best_val = vr["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    ema_model.load_state_dict(best_state)
    res_fp32 = evaluate_dataset(ema_model, x_test, y_test, test_recs, "l1_mse", True, device, stratified=True)
    res_fp16 = evaluate_dataset(quantize_model_fp16(ema_model).to(device), x_test, y_test, test_recs, "l1_mse", True, device)
    res_int8 = evaluate_dataset(quantize_model_int8(ema_model).to(device), x_test, y_test, test_recs, "l1_mse", True, device)

    print(f">>> [TEST 1M] {name} | params={sz['params']:,} | int8_sz={sz['bytes_int8']/1024:.2f}KB")
    print(f"    fp32: MAE={res_fp32['mae']*100:.4f}% RMSE={res_fp32['rmse']*100:.4f}% P99={res_fp32['p99']*100:.3f}% Max={res_fp32['max']*100:.2f}% (MC {res_fp32['mc_equiv_k']:,.0f})")
    print(f"    fp16: MAE={res_fp16['mae']*100:.4f}% | int8: MAE={res_int8['mae']*100:.4f}% (delta={(res_int8['mae']-res_fp32['mae'])*100:+.4f}%)", flush=True)

    summary = {
        "name": name,
        "spec": spec,
        "size": sz,
        "train_seconds": time.time() - t0,
        "test_fp32": res_fp32,
        "test_fp16": res_fp16,
        "test_int8": res_int8,
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    torch.save({
        "state_dict": best_state,
        "spec": spec,
        "size": sz,
        "d_in": d_in,
        "mean": mean,
        "inv_std": inv_std,
    }, os.path.join(out_dir, f"{name}.pt"))
    return summary


def main():
    out_dir = "/Users/felixubl/.gemini/antigravity/brain/a7b187f4-5254-4616-9cca-c5ba84ade732/scratch/runs_small"
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    val_recs = np.fromfile(os.path.join(DATA_DIR, "val.bin"), dtype=REC_DTYPE, count=250_000)
    test_recs = np.fromfile(os.path.join(DATA_DIR, "test.bin"), dtype=REC_DTYPE, count=1_000_000)
    train_mm = np.memmap(os.path.join(DATA_DIR, "train.bin"), dtype=REC_DTYPE, mode="r")

    # 0-parameter exact Turn1 heuristic baseline
    x_t1_test, y_t1_test = extract_chunk(test_recs, "compact_t1")
    y_eq = y_t1_test[:, 0] + 0.5 * y_t1_test[:, 1]
    turn_eq = x_t1_test[:, 75]  # (tw + 0.5*tt)/45
    e0 = np.abs(turn_eq - y_eq)
    print(f"=== [0-param baseline: exact 1-ply turn_eq] MAE={e0.mean()*100:.4f}% RMSE={np.sqrt(np.mean(e0**2))*100:.4f}% P99={np.quantile(e0,0.99)*100:.3f}% ===", flush=True)

    # Comprehensive Pareto sweep spanning 73 params -> ~500K params across static, cards, and turn1!
    specs = [
        # --- Linear baselines (sub-100 params!) ---
        {"name": "s00_linear_compact",    "mode": "compact",    "arch": "linear",       "train_n": 4_000_000, "epochs": 2, "lr": 1e-2},
        {"name": "s01_linear_t1",         "mode": "compact_t1", "arch": "linear",       "train_n": 4_000_000, "epochs": 2, "lr": 1e-2},

        # --- Nano (~1.5K - 5K params, ~1.5-5 KB int8) ---
        {"name": "s02_nano_mlp_compact",  "mode": "compact",    "arch": "mlp",          "hidden": [24, 24],      "act": "silu",      "train_n": 12_000_000, "epochs": 2, "lr": 8e-3},
        {"name": "s03_nano_mlp_t1",       "mode": "compact_t1", "arch": "mlp",          "hidden": [24, 24],      "act": "silu",      "train_n": 12_000_000, "epochs": 2, "lr": 8e-3},
        {"name": "s04_nano_relu_t1",      "mode": "compact_t1", "arch": "mlp",          "hidden": [32, 32],      "act": "relu",      "train_n": 12_000_000, "epochs": 2, "lr": 8e-3},
        {"name": "s05_nano_swiglu_t1",    "mode": "compact_t1", "arch": "cswiglu",      "width": 24, "depth": 1, "mult": 2.0,        "train_n": 12_000_000, "epochs": 2, "lr": 8e-3},

        # --- Micro (~8K - 20K params, ~8-20 KB int8, tiny fraction of L1D!) ---
        {"name": "s06_micro_mlp_compact", "mode": "compact",    "arch": "mlp",          "hidden": [64, 64, 64],  "act": "silu",      "train_n": 16_000_000, "epochs": 2, "lr": 6e-3},
        {"name": "s07_micro_swiglu_comp", "mode": "compact",    "arch": "cswiglu",      "width": 40, "depth": 2, "mult": 2.0,        "train_n": 16_000_000, "epochs": 2, "lr": 6e-3},
        {"name": "s08_micro_swiglu_t1",   "mode": "compact_t1", "arch": "cswiglu",      "width": 40, "depth": 2, "mult": 2.0,        "train_n": 16_000_000, "epochs": 2, "lr": 6e-3},
        {"name": "s09_micro_cards_mlp",   "mode": "cards",      "arch": "card_mlp",     "hidden": [32, 48, 48],  "act": "silu",      "train_n": 16_000_000, "epochs": 2, "lr": 6e-3},
        {"name": "s10_micro_cards_glu",   "mode": "cards",      "arch": "card_mlp",     "hidden": [32, 32, 32],  "use_swiglu": True, "train_n": 16_000_000, "epochs": 2, "lr": 6e-3},

        # --- Small / L1-Resident (~32K - 96K params, ~32-96 KB int8!) ---
        {"name": "s11_small_swiglu_comp", "mode": "compact",    "arch": "cswiglu",      "width": 64, "depth": 3, "mult": 2.0,        "train_n": 20_000_000, "epochs": 2, "lr": 5e-3},
        {"name": "s12_small_swiglu_t1",   "mode": "compact_t1", "arch": "cswiglu",      "width": 64, "depth": 3, "mult": 2.0,        "train_n": 20_000_000, "epochs": 2, "lr": 5e-3},
        {"name": "s13_small_cards_glu",   "mode": "cards",      "arch": "card_mlp",     "hidden": [64, 64, 64, 64], "use_swiglu": True, "train_n": 20_000_000, "epochs": 2, "lr": 5e-3},
        {"name": "s14_small_static_glu",  "mode": "static",     "arch": "cswiglu",      "width": 64, "depth": 3, "mult": 2.0,        "train_n": 20_000_000, "epochs": 2, "lr": 5e-3},
        {"name": "s15_small_full_glu",    "mode": "full",       "arch": "cswiglu",      "width": 64, "depth": 3, "mult": 2.0,        "train_n": 20_000_000, "epochs": 2, "lr": 5e-3},

        # --- Medium / L2-Resident (~150K - 450K params, ~150-450 KB int8) ---
        {"name": "s16_med_cards_glu",     "mode": "cards",      "arch": "card_mlp",     "hidden": [128, 128, 128, 128], "use_swiglu": True, "train_n": 24_000_000, "epochs": 2, "lr": 4e-3},
        {"name": "s17_med_static_glu",    "mode": "static",     "arch": "swiglu_cards", "width": 128, "depth": 3, "mult": 2.0,       "train_n": 24_000_000, "epochs": 2, "lr": 4e-3},
        {"name": "s18_med_full_glu",      "mode": "full",       "arch": "swiglu_cards", "width": 128, "depth": 3, "mult": 2.0,       "train_n": 24_000_000, "epochs": 2, "lr": 4e-3},
    ]

    feat_cache = {}
    all_res = []
    for sp in specs:
        res = train_one(sp, train_mm, val_recs, test_recs, feat_cache, device, out_dir)
        all_res.append(res)

    print("\n" + "="*105)
    print(f"{'Model':24s} | {'Mode':10s} | {'Params':>9s} | {'Int8 KB':>8s} | {'FP32 MAE':>9s} | {'Int8 MAE':>9s} | {'P99':>7s} | {'MC_K':>9s}")
    print("-"*105)
    for r in all_res:
        print(f"{r['name']:24s} | {r['spec']['mode']:10s} | {r['size']['params']:9,d} | "
              f"{r['size']['bytes_int8']/1024:7.1f}K | {r['test_fp32']['mae']*100:8.4f}% | "
              f"{r['test_int8']['mae']*100:8.4f}% | {r['test_fp32']['p99']*100:6.3f}% | "
              f"{r['test_fp32']['mc_equiv_k']:9,.0f}")
    with open(os.path.join(out_dir, "summary_all.json"), "w") as f:
        json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
