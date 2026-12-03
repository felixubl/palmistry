#!/usr/bin/env python3
"""
High-throughput PyTorch MPS training & ablation harness for palmistry flop equity models (v2).

Key findings from v1 ablations incorporated:
  - Direct L1 / L1+MSE loss beats WTL CE-dominated loss by 2.5x on equity MAE.
  - Shifted sigmoid (1.04*sigmoid(z) - 0.02) lets models hit exact 1.0000 (drawing dead) at finite logits.
  - Per-feature standardization (mean/std) eliminates conditioning imbalance when mixing raw cards & dense features.
  - Supports pure card embeddings (7x52 slot-card + rank + suit), tabular features, and dual-stream fusion.
"""

import argparse
import ctypes
import json
import math
import os
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = "/Users/felixubl/.gemini/antigravity/brain/a7b187f4-5254-4616-9cca-c5ba84ade732/scratch/flop_data"
LIB_PATH = "/Users/felixubl/code/palmistry3/build/libflop_feat.dylib"

MODE_MAP = {
    "raw": (0, 119),
    "compact": (1, 72),
    "compact_t1": (2, 98),
    "static": (3, 360),
    "full": (4, 386),
    "cards": (-1, 0),  # pure 7-card integer IDs (no float feature vector)
}

REC_DTYPE = np.dtype([
    ("c", np.uint8, (7,)),
    ("flags", np.uint8),
    ("wins", np.uint16),
    ("ties", np.uint16),
])

_LIB = None
def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(LIB_PATH)
        _LIB.extract_features_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p
        ]
    return _LIB


def extract_chunk(recs: np.ndarray, mode_name: str, num_threads: int = 10):
    mode_id, dim = MODE_MAP[mode_name]
    n = len(recs)
    recs_c = np.ascontiguousarray(recs)
    if mode_id < 0:
        x = np.zeros((n, 1), dtype=np.float32)
        w = recs_c["wins"].astype(np.float32) / 990.0
        t = recs_c["ties"].astype(np.float32) / 990.0
        l = (990.0 - recs_c["wins"].astype(np.float32) - recs_c["ties"].astype(np.float32)) / 990.0
        y = np.stack([w, t, l], axis=-1)
        return x, y
    x = np.empty((n, dim), dtype=np.float32)
    y = np.empty((n, 3), dtype=np.float32)
    get_lib().extract_features_batch(
        recs_c.ctypes.data, n, mode_id, num_threads, x.ctypes.data, y.ctypes.data
    )
    return x, y


# ==================== Building Blocks & Architectures ====================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLUBlock(nn.Module):
    def __init__(self, d: int, mult: float = 2.0, dropout: float = 0.0, depth: int = 4):
        super().__init__()
        h = max(16, int(round(d * mult / 8) * 8))
        self.norm = RMSNorm(d)
        self.w_gate_up = nn.Linear(d, 2 * h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(max(1, 2 * depth)))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        u, v = self.w_gate_up(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w_down(F.silu(u) * v))


class ResMLPBlock(nn.Module):
    def __init__(self, d: int, act: str = "silu", dropout: float = 0.0):
        super().__init__()
        self.norm = RMSNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.act = {"silu": F.silu, "relu": F.relu, "gelu": F.gelu, "hardswish": F.hardswish}[act]
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = self.act(self.fc1(self.norm(x)))
        return x + self.drop(self.fc2(h))


class CrossLayerV2(nn.Module):
    def __init__(self, d: int, rank: int = 32):
        super().__init__()
        self.v = nn.Linear(d, rank, bias=False)
        self.u = nn.Linear(rank, d, bias=True)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def forward(self, x0, xl):
        return xl + x0 * self.u(self.v(xl))


class CardSlotEmbed(nn.Module):
    """Per-slot card embedding: sums slot-specific 52-card emb + rank emb + suit emb (zero matmul!)."""
    def __init__(self, d_out: int):
        super().__init__()
        # 7 slots * 52 cards = 364 entries; decomposes cleanly to 7 vector adds at inference!
        self.card_emb = nn.Embedding(7 * 52, d_out)
        self.rank_emb = nn.Embedding(7 * 13, d_out)
        self.suit_emb = nn.Embedding(7 * 4, d_out)
        nn.init.normal_(self.card_emb.weight, std=0.05)
        nn.init.normal_(self.rank_emb.weight, std=0.05)
        nn.init.normal_(self.suit_emb.weight, std=0.05)
        self.register_buffer("c_off", torch.arange(7, dtype=torch.long) * 52)
        self.register_buffer("r_off", torch.arange(7, dtype=torch.long) * 13)
        self.register_buffer("s_off", torch.arange(7, dtype=torch.long) * 4)

    def forward(self, cards):
        # cards: [B, 7] long in 0..51
        ranks = cards % 13
        suits = cards // 13
        e = (self.card_emb(cards + self.c_off)
             + self.rank_emb(ranks + self.r_off)
             + self.suit_emb(suits + self.s_off))
        return e.sum(dim=1)  # [B, d_out]


class PlainMLP(nn.Module):
    """Ultra-lean feed-forward MLP for micro / L1-resident models (pure NEON friendly)."""
    def __init__(self, d_in: int, hidden: list, out_dim: int = 1, act: str = "relu",
                 skip: bool = False, use_cards: bool = False):
        super().__init__()
        self.act = {"silu": F.silu, "relu": F.relu, "gelu": F.gelu, "hardswish": F.hardswish}[act]
        self.skip = skip
        self.use_cards = use_cards
        self.d_in = d_in
        first_w = hidden[0]
        if use_cards:
            # Pure 7*52 table lookup directly into first_w! (Foldable to single 364 x first_w table!)
            self.card_table = nn.Embedding(7 * 52, first_w)
            nn.init.normal_(self.card_table.weight, std=0.1)
            self.register_buffer("c_off", torch.arange(7, dtype=torch.long) * 52)
            self.card_bias = nn.Parameter(torch.zeros(first_w))
        if d_in > 0:
            self.in_proj = nn.Linear(d_in, first_w, bias=(not use_cards))
        layers = []
        prev = first_w
        for h in hidden[1:]:
            layers.append(nn.Linear(prev, h))
            prev = h
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(prev, out_dim)

    def forward(self, x, cards=None):
        h = 0
        if self.use_cards:
            h = self.card_table(cards + self.c_off).sum(dim=1) + self.card_bias
        if self.d_in > 0:
            h = h + self.in_proj(x)
        h = self.act(h)
        for layer in self.layers:
            nxt = self.act(layer(h))
            if self.skip and nxt.shape == h.shape:
                h = h + nxt
            else:
                h = nxt
        return self.head(h)


class SwiGLUNet(nn.Module):
    """Dual-stream or single-stream SwiGLU residual network (optionally with DCN-v2 cross layers)."""
    def __init__(self, d_in: int, width: int = 256, depth: int = 4, mult: float = 2.0,
                 n_cross: int = 0, cross_rank: int = 48, out_dim: int = 1,
                 use_cards: bool = True, dropout: float = 0.0):
        super().__init__()
        self.d_in = d_in
        self.use_cards = use_cards
        if use_cards:
            self.card_emb = CardSlotEmbed(width)
        if d_in > 0:
            self.stem = nn.Linear(d_in, width)
        self.crosses = nn.ModuleList([CrossLayerV2(width, rank=cross_rank) for _ in range(n_cross)])
        self.blocks = nn.ModuleList([SwiGLUBlock(width, mult=mult, dropout=dropout, depth=depth) for _ in range(depth)])
        self.norm = RMSNorm(width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x, cards=None):
        x0 = 0
        if self.use_cards:
            x0 = x0 + self.card_emb(cards)
        if self.d_in > 0:
            x0 = x0 + self.stem(x)
        h = x0
        for c in self.crosses:
            h = c(x0, h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


class ResMLPNet(nn.Module):
    def __init__(self, d_in: int, width: int = 256, depth: int = 4, out_dim: int = 1,
                 act: str = "silu", use_cards: bool = True):
        super().__init__()
        self.d_in = d_in
        self.use_cards = use_cards
        if use_cards:
            self.card_emb = CardSlotEmbed(width)
        if d_in > 0:
            self.stem = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([ResMLPBlock(width, act=act) for _ in range(depth)])
        self.norm = RMSNorm(width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x, cards=None):
        h = 0
        if self.use_cards:
            h = h + self.card_emb(cards)
        if self.d_in > 0:
            h = h + self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


class CardTransformerHybrid(nn.Module):
    """7-Card Transformer encoder fused with tabular features + Cross + SwiGLU trunk."""
    def __init__(self, d_in: int, width: int = 256, depth: int = 4,
                 d_tok: int = 64, n_heads: int = 4, n_tf_layers: int = 3,
                 n_cross: int = 2, cross_rank: int = 48,
                 mult: float = 2.0, out_dim: int = 1, dropout: float = 0.0):
        super().__init__()
        self.d_in = d_in
        self.card_emb = nn.Embedding(52, d_tok)
        self.rank_emb = nn.Embedding(13, d_tok)
        self.suit_emb = nn.Embedding(4, d_tok)
        self.slot_emb = nn.Embedding(7, d_tok)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_tok, nhead=n_heads, dim_feedforward=d_tok * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.tf = nn.TransformerEncoder(enc_layer, num_layers=n_tf_layers)
        self.tf_norm = RMSNorm(d_tok)
        self.tok_proj = nn.Linear(7 * d_tok, width)
        if d_in > 0:
            self.tab_proj = nn.Linear(d_in, width)
        self.crosses = nn.ModuleList([CrossLayerV2(width, rank=cross_rank) for _ in range(n_cross)])
        self.blocks = nn.ModuleList([SwiGLUBlock(width, mult=mult, dropout=dropout, depth=depth) for _ in range(depth)])
        self.norm = RMSNorm(width)
        self.head = nn.Linear(width, out_dim)
        self.register_buffer("slots", torch.arange(7, dtype=torch.long))

    def forward(self, x, cards):
        ranks = cards % 13
        suits = cards // 13
        tok = (self.card_emb(cards) + self.rank_emb(ranks)
               + self.suit_emb(suits) + self.slot_emb(self.slots).unsqueeze(0))
        tok = self.tf_norm(self.tf(tok)).flatten(1)
        x0 = self.tok_proj(tok)
        if self.d_in > 0:
            x0 = x0 + self.tab_proj(x)
        h = x0
        for c in self.crosses:
            h = c(x0, h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def build_model(args, d_in: int) -> nn.Module:
    out_dim = 3 if args.loss in ("wtl", "l1_wtl") else 1
    use_cards = args.use_cards or (args.mode == "cards")
    if args.arch == "mlp":
        hidden = [int(s) for s in args.hidden.split(",")] if args.hidden else [args.width] * args.depth
        return PlainMLP(d_in, hidden, out_dim=out_dim, act=args.act, skip=args.skip, use_cards=use_cards)
    if args.arch == "resmlp":
        return ResMLPNet(d_in, width=args.width, depth=args.depth, out_dim=out_dim, act=args.act, use_cards=use_cards)
    if args.arch == "swiglu":
        return SwiGLUNet(d_in, width=args.width, depth=args.depth, mult=args.mult, n_cross=0,
                         out_dim=out_dim, use_cards=use_cards, dropout=args.dropout)
    if args.arch == "cross_swiglu":
        return SwiGLUNet(d_in, width=args.width, depth=args.depth, mult=args.mult,
                         n_cross=args.n_cross, cross_rank=args.cross_rank,
                         out_dim=out_dim, use_cards=use_cards, dropout=args.dropout)
    if args.arch == "card_transformer":
        return CardTransformerHybrid(d_in, width=args.width, depth=args.depth,
                                     d_tok=args.d_tok, n_heads=args.n_heads, n_tf_layers=args.tf_layers,
                                     n_cross=args.n_cross, cross_rank=args.cross_rank,
                                     mult=args.mult, out_dim=out_dim, dropout=args.dropout)
    raise ValueError(f"Unknown arch: {args.arch}")


def logits_to_eq(logits, loss_type: str, shifted: bool = True):
    if loss_type in ("wtl", "l1_wtl"):
        p = F.softmax(logits, dim=-1)
        return p[:, 0] + 0.5 * p[:, 1], p
    z = logits.squeeze(-1)
    if shifted:
        # Allows hitting exact 0.0 and 1.0 (drawing dead) at finite logits z=+-3.89
        eq = 1.04 * torch.sigmoid(z) - 0.02
    else:
        eq = torch.sigmoid(z)
    return eq, None


def compute_loss(logits, y_wtl, loss_type: str, shifted: bool = True,
                 ce_w: float = 0.01, mse_w: float = 2.0):
    y_eq = y_wtl[:, 0] + 0.5 * y_wtl[:, 1]
    if loss_type == "l1":
        eq_hat, _ = logits_to_eq(logits, loss_type, shifted)
        return F.l1_loss(eq_hat, y_eq), eq_hat
    if loss_type == "l1_mse":
        eq_hat, _ = logits_to_eq(logits, loss_type, shifted)
        return F.l1_loss(eq_hat, y_eq) + mse_w * F.mse_loss(eq_hat, y_eq), eq_hat
    if loss_type == "l1_wtl":
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        eq_hat = p[:, 0] + 0.5 * p[:, 1]
        ce = -(y_wtl * log_p).sum(dim=-1).mean()
        return F.l1_loss(eq_hat, y_eq) + mse_w * F.mse_loss(eq_hat, y_eq) + ce_w * ce, eq_hat
    if loss_type == "wtl":
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        eq_hat = p[:, 0] + 0.5 * p[:, 1]
        ce = -(y_wtl * log_p).sum(dim=-1).mean()
        return ce + 2.0 * F.l1_loss(eq_hat, y_eq), eq_hat
    raise ValueError(loss_type)


@torch.no_grad()
def evaluate_dataset(model, x_np, y_np, recs, loss_type: str, shifted: bool, device,
                     batch_size: int = 16384, stratified: bool = False,
                     return_preds: bool = False):
    model.eval()
    n = len(recs)
    eq_pred = np.empty(n, dtype=np.float32)
    p_pred = np.empty((n, 3), dtype=np.float32) if loss_type in ("wtl", "l1_wtl") else None
    cards_all = recs["c"].astype(np.int64)

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(x_np[i:i+batch_size]).to(device, non_blocking=True)
        cb = torch.from_numpy(cards_all[i:i+batch_size]).to(device, non_blocking=True)
        logits = model(xb, cb)
        eq, p = logits_to_eq(logits, loss_type, shifted)
        eq = torch.clamp(eq, 0.0, 1.0)
        eq_pred[i:i+batch_size] = eq.cpu().numpy()
        if p is not None:
            p_pred[i:i+batch_size] = p.cpu().numpy()

    sym_mask = (recs["flags"] & 2) != 0
    eq_pred[sym_mask] = 0.5

    y_eq = y_np[:, 0] + 0.5 * y_np[:, 1]
    err = np.abs(eq_pred - y_eq)
    mae = float(err.mean())
    rmse = float(np.sqrt(np.mean((eq_pred - y_eq) ** 2)))
    p95 = float(np.quantile(err, 0.95))
    p99 = float(np.quantile(err, 0.99))
    p999 = float(np.quantile(err, 0.999))
    max_e = float(err.max())
    mc_equiv = (0.29145 / max(mae, 1e-9)) ** 2

    res = {
        "mae": mae,
        "rmse": rmse,
        "p95": p95,
        "p99": p99,
        "p999": p999,
        "max": max_e,
        "mc_equiv_k": mc_equiv,
    }
    if p_pred is not None:
        res["tie_mae"] = float(np.abs(p_pred[:, 1] - y_np[:, 1]).mean())

    if stratified:
        c = recs["c"]
        suits = c // 13
        ranks = c % 13
        b_suits = suits[:, 4:7]
        b_ranks = ranks[:, 4:7]
        monotone = (b_suits[:, 0] == b_suits[:, 1]) & (b_suits[:, 1] == b_suits[:, 2])
        paired_b = (b_ranks[:, 0] == b_ranks[:, 1]) | (b_ranks[:, 1] == b_ranks[:, 2]) | (b_ranks[:, 0] == b_ranks[:, 2])
        tied_e5 = ((recs["flags"] & 1) != 0) & (~sym_mask)
        h_s0 = (suits[:, 0] == 0).astype(np.int32) + (suits[:, 1] == 0).astype(np.int32) + \
               (suits[:, 4] == 0).astype(np.int32) + (suits[:, 5] == 0).astype(np.int32) + (suits[:, 6] == 0).astype(np.int32)
        v_s0 = (suits[:, 2] == 0).astype(np.int32) + (suits[:, 3] == 0).astype(np.int32) + \
               (suits[:, 4] == 0).astype(np.int32) + (suits[:, 5] == 0).astype(np.int32) + (suits[:, 6] == 0).astype(np.int32)
        flush_draw = (h_s0 == 4) | (v_s0 == 4)
        close_eq = (y_eq >= 0.40) & (y_eq <= 0.65)
        dog_ahead = (y_eq < 0.50)
        heavy_fav = (y_eq >= 0.90)

        strata = {}
        for sname, m in [
            ("eval5_tied_nonsym", tied_e5),
            ("flush_draw", flush_draw),
            ("monotone_flop", monotone),
            ("paired_flop", paired_b),
            ("close_40_65", close_eq),
            ("draw_favorite_lt50", dog_ahead),
            ("heavy_fav_ge90", heavy_fav),
        ]:
            if m.sum() > 0:
                strata[sname] = {
                    "n": int(m.sum()),
                    "mae": float(err[m].mean()),
                    "p99": float(np.quantile(err[m], 0.99)),
                }
        res["strata"] = strata
    if return_preds:
        return res, eq_pred
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--mode", type=str, default="static", choices=list(MODE_MAP.keys()))
    p.add_argument("--arch", type=str, default="swiglu",
                   choices=["mlp", "resmlp", "swiglu", "cross_swiglu", "card_transformer"])
    p.add_argument("--loss", type=str, default="l1_mse", choices=["l1", "l1_mse", "l1_wtl", "wtl"])
    p.add_argument("--use_cards", action="store_true")
    p.add_argument("--no_std", action="store_true", help="Disable feature standardization")
    p.add_argument("--no_shift", action="store_true", help="Disable shifted sigmoid")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--hidden", type=str, default="")
    p.add_argument("--act", type=str, default="silu")
    p.add_argument("--skip", action="store_true")
    p.add_argument("--mult", type=float, default=2.0)
    p.add_argument("--n_cross", type=int, default=2)
    p.add_argument("--cross_rank", type=int, default=48)
    p.add_argument("--d_tok", type=int, default=64)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--tf_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--ce_w", type=float, default=0.01)
    p.add_argument("--mse_w", type=float, default=2.0)

    p.add_argument("--train_n", type=int, default=4_000_000)
    p.add_argument("--chunk_n", type=int, default=4_000_000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_dir", type=str, default=DATA_DIR)
    p.add_argument("--train_file", type=str, default="train.bin")
    p.add_argument("--out_dir", type=str, default="/Users/felixubl/.gemini/antigravity/brain/a7b187f4-5254-4616-9cca-c5ba84ade732/scratch/runs")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--save_preds", action="store_true")
    p.add_argument("--dump_worst", type=int, default=0)
    p.add_argument("--bf16", action="store_true", help="Use bf16 autocast for first 85% of steps, then fp32 polish")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--eval_test_n", type=int, default=1_000_000)
    p.add_argument("--val_n", type=int, default=250_000)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    shifted = not args.no_shift

    _, d_in = MODE_MAP[args.mode]
    model = build_model(args, d_in).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== [{args.name}] mode={args.mode}({d_in}) cards={args.use_cards or args.mode=='cards'} "
          f"arch={args.arch} loss={args.loss} params={n_params:,} "
          f"({n_params*4/1024:.1f} KB fp32 / {n_params/1024:.1f} KB int8) ===", flush=True)

    # Load val & test
    t0 = time.time()
    val_recs = np.fromfile(os.path.join(args.data_dir, "val.bin"), dtype=REC_DTYPE, count=args.val_n)
    test_recs = np.fromfile(os.path.join(args.data_dir, "test.bin"), dtype=REC_DTYPE, count=args.eval_test_n)
    x_val, y_val = extract_chunk(val_recs, args.mode)
    x_test, y_test = extract_chunk(test_recs, args.mode)
    train_mm = np.memmap(os.path.join(args.data_dir, args.train_file), dtype=REC_DTYPE, mode="r")
    max_train = min(len(train_mm), args.train_n)

    # Compute exact standardization stats on 250k train sample (zero leakage!)
    mean = None
    inv_std = None
    if d_in > 0 and not args.no_std:
        stat_recs = np.array(train_mm[:min(250_000, max_train)], copy=True)
        xs, _ = extract_chunk(stat_recs, args.mode)
        mean = xs.mean(axis=0, keepdims=True).astype(np.float32)
        std = xs.std(axis=0, keepdims=True).astype(np.float32)
        safe_std = np.where(std > 1e-4, std, 1.0).astype(np.float32)
        inv_std = np.where(std > 1e-4, 1.0 / safe_std, 0.0).astype(np.float32)
        x_val = (x_val - mean) * inv_std
        x_test = (x_test - mean) * inv_std

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if ck.get("mean") is not None and mean is not None:
            mean = ck["mean"]
            inv_std = ck["inv_std"]
            x_val, y_val = extract_chunk(val_recs, args.mode)
            x_test, y_test = extract_chunk(test_recs, args.mode)
            x_val = (x_val - mean) * inv_std
            x_test = (x_test - mean) * inv_std
        print(f"Loaded checkpoint from {args.resume}", flush=True)

    print(f"Prepared val({len(val_recs):,}) + test({len(test_recs):,}) in {time.time()-t0:.2f}s | train_pool={max_train:,}", flush=True)

    decay, no_decay = [], []
    for n, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "emb" not in n and "card_table" not in n:
            decay.append(param)
        else:
            no_decay.append(param)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.wd},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.98))

    total_steps = args.epochs * ((max_train + args.batch_size - 1) // args.batch_size)
    warmup_steps = min(500, max(50, total_steps // 20))

    def get_lr(step):
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    ema_model = deepcopy(model) if args.ema > 0 else None

    cached_x = cached_y = cached_cards = None
    if max_train <= args.chunk_n:
        tc = time.time()
        tr_recs = np.array(train_mm[:max_train], copy=True)
        cached_x, cached_y = extract_chunk(tr_recs, args.mode)
        if mean is not None:
            cached_x -= mean
            cached_x *= inv_std
        cached_cards = tr_recs["c"].astype(np.int64)
        print(f"Cached full train features ({max_train:,}) in {time.time()-tc:.2f}s", flush=True)

    step = 0
    best_val_mae = 1e9
    best_state = None
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        n_batches = 0

        if cached_x is not None:
            chunks = [(0, max_train)]
        else:
            chunks = [(s, min(max_train, s + args.chunk_n)) for s in range(0, max_train, args.chunk_n)]
            np.random.shuffle(chunks)

        seen_ep = 0
        next_log = 10_000_000
        for cs, ce in chunks:
            if cached_x is not None:
                xc, yc, cc = cached_x, cached_y, cached_cards
                n_c = len(yc)
                perm = np.random.permutation(n_c)
            else:
                tr_recs = np.array(train_mm[cs:ce], copy=True)
                xc, yc = extract_chunk(tr_recs, args.mode)
                if mean is not None:
                    xc -= mean
                    xc *= inv_std
                cc = tr_recs["c"].astype(np.int64)
                n_c = len(yc)
                perm = None  # train.bin is already i.i.d. uniform random

            for bi in range(0, n_c, args.batch_size):
                if perm is not None:
                    idx = perm[bi:bi + args.batch_size]
                    xb = torch.from_numpy(xc[idx]).to(device, non_blocking=True)
                    yb = torch.from_numpy(yc[idx]).to(device, non_blocking=True)
                    cb = torch.from_numpy(cc[idx]).to(device, non_blocking=True)
                else:
                    be = min(n_c, bi + args.batch_size)
                    xb = torch.from_numpy(xc[bi:be]).to(device, non_blocking=True)
                    yb = torch.from_numpy(yc[bi:be]).to(device, non_blocking=True)
                    cb = torch.from_numpy(cc[bi:be]).to(device, non_blocking=True)

                lr = get_lr(step)
                for g in opt.param_groups:
                    g["lr"] = lr

                use_bf16 = args.bf16 and (step < int(0.75 * total_steps))
                opt.zero_grad(set_to_none=True)
                with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(xb, cb)
                loss, _ = compute_loss(logits.float(), yb, args.loss, shifted, args.ce_w, args.mse_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if ema_model is not None:
                    d = min(args.ema, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        for ep, mp in zip(ema_model.parameters(), model.parameters()):
                            ep.mul_(d).add_(mp, alpha=1.0 - d)

                running_loss += float(loss.item())
                n_batches += 1
                step += 1
                seen_ep += len(yb)

            if max_train >= 20_000_000 and seen_ep >= next_log:
                dt_now = time.time() - ep_t0
                eval_m = ema_model if ema_model is not None else model
                vr = evaluate_dataset(eval_m, x_val[:100_000], y_val[:100_000], val_recs[:100_000], args.loss, shifted, device)
                print(f"    ep {epoch} | {seen_ep/1e6:5.1f}M/{max_train/1e6:.0f}M ({dt_now:5.1f}s, {seen_ep/dt_now/1e3:5.1f}k ex/s) "
                      f"| lr={lr:.2e} bf16={int(use_bf16)} | val100k MAE={vr['mae']*100:.4f}% P99={vr['p99']*100:.3f}%", flush=True)
                model.train()
                next_log += 10_000_000

        eval_m = ema_model if ema_model is not None else model
        val_res = evaluate_dataset(eval_m, x_val, y_val, val_recs, args.loss, shifted, device)
        dt = time.time() - ep_t0
        print(f"  ep {epoch:2d}/{args.epochs} ({dt:5.1f}s) | loss={running_loss/max(1,n_batches):.6f} "
              f"| val MAE={val_res['mae']*100:.4f}% RMSE={val_res['rmse']*100:.4f}% "
              f"P99={val_res['p99']*100:.3f}% max={val_res['max']*100:.2f}% "
              f"(~MC {val_res['mc_equiv_k']:,.0f})", flush=True)
        if val_res["mae"] < best_val_mae:
            best_val_mae = val_res["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}

    eval_m = ema_model if ema_model is not None else model
    eval_m.load_state_dict(best_state)
    test_res, test_preds = evaluate_dataset(
        eval_m, x_test, y_test, test_recs, args.loss, shifted, device,
        stratified=True, return_preds=True
    )
    total_time = time.time() - t_train_start

    if args.save_preds:
        np.save(os.path.join(args.out_dir, f"{args.name}_test_preds.npy"), test_preds)

    if args.dump_worst > 0:
        RANKS = "23456789TJQKA"
        SUITS = "cdhs"
        def fmt_card(c): return RANKS[c % 13] + SUITS[c // 13]
        y_eq = y_test[:, 0] + 0.5 * y_test[:, 1]
        errs = np.abs(test_preds - y_eq)
        top_idx = np.argsort(errs)[-args.dump_worst:][::-1]
        print(f"\n--- Top {args.dump_worst} Worst Errors on 1M Test ---")
        for idx in top_idx:
            cc = test_recs["c"][idx]
            h_str = fmt_card(cc[0]) + fmt_card(cc[1])
            v_str = fmt_card(cc[2]) + fmt_card(cc[3])
            b_str = fmt_card(cc[4]) + fmt_card(cc[5]) + fmt_card(cc[6])
            print(f"  H={h_str} V={v_str} B={b_str} | true={y_eq[idx]*100:6.2f}% "
                  f"pred={test_preds[idx]*100:6.2f}% err={errs[idx]*100:5.2f}% "
                  f"(w={test_recs['wins'][idx]} t={test_recs['ties'][idx]})")

    print(f"\n>>> [TEST 1M] {args.name} | params={n_params:,} | time={total_time:.1f}s")
    print(f"    MAE={test_res['mae']*100:.4f}% | RMSE={test_res['rmse']*100:.4f}% | "
          f"P95={test_res['p95']*100:.3f}% | P99={test_res['p99']*100:.3f}% | "
          f"P99.9={test_res['p999']*100:.2f}% | Max={test_res['max']*100:.2f}% | "
          f"MC_equiv=K={test_res['mc_equiv_k']:,.0f}")
    if "tie_mae" in test_res:
        print(f"    Tie-prob MAE={test_res['tie_mae']*100:.4f}%")
    for sname, sv in test_res["strata"].items():
        print(f"      - {sname:20s} (n={sv['n']:7,d}): MAE={sv['mae']*100:.4f}% P99={sv['p99']*100:.3f}%")

    summary = {
        "name": args.name,
        "args": vars(args),
        "n_params": n_params,
        "train_seconds": total_time,
        "best_val_mae": best_val_mae,
        "test": test_res,
    }
    with open(os.path.join(args.out_dir, f"{args.name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if args.save_ckpt:
        torch.save({
            "state_dict": best_state,
            "args": vars(args),
            "d_in": d_in,
            "n_params": n_params,
            "mean": mean,
            "inv_std": inv_std,
            "shifted": shifted,
        }, os.path.join(args.out_dir, f"{args.name}.pt"))


if __name__ == "__main__":
    main()
