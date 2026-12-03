#!/usr/bin/env python3
"""
Board-Disjoint Generalization Audit:
Holds out 10% of the 1,755 suit-isomorphic canonical Texas Hold'em flops completely
from training (~175 unseen flop boards), trains a SwiGLU model ONLY on the remaining
90% of canonical flops, and compares MAE on:
  1) Unseen matchups on seen flops
  2) Completely UNSEEN canonical flops (zero board overlap!)

Proves the model learns generalizable poker combinatorics rather than memorizing
the 1,755 canonical flop boards.
"""

import json
import math
import os
import sys
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_flop import DATA_DIR, REC_DTYPE, SwiGLUNet, extract_chunk, evaluate_dataset


def canonical_flop_keys(cards: np.ndarray) -> np.ndarray:
    """Compute suit-isomorphic canonical board key for B = cards[:, 4:7]."""
    b = cards[:, 4:7]
    r = b % 13
    s = b // 13
    # Canonical board texture: sorted ranks desc + suit pattern (monotone=0, two-tone hi-mid=1, hi-lo=2, mid-lo=3, rainbow=4)
    # Note: cards[:, 4:7] are already sorted by rank desc!
    s0, s1, s2 = s[:, 0], s[:, 1], s[:, 2]
    pat = np.where((s0 == s1) & (s1 == s2), 0,
          np.where(s0 == s1, 1,
          np.where(s0 == s2, 2,
          np.where(s1 == s2, 3, 4))))
    return (r[:, 0].astype(np.int64) * 169 + r[:, 1].astype(np.int64) * 13 + r[:, 2].astype(np.int64)) * 5 + pat


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_mm = np.memmap(os.path.join(DATA_DIR, "train.bin"), dtype=REC_DTYPE, mode="r")
    test_recs = np.fromfile(os.path.join(DATA_DIR, "test.bin"), dtype=REC_DTYPE, count=500_000)

    # Identify all unique canonical flop keys and deterministically hold out 10%
    test_bkeys = canonical_flop_keys(test_recs["c"])
    uniq_flops = np.unique(test_bkeys)
    rng = np.random.default_rng(2026)
    holdout_flops = set(rng.choice(uniq_flops, size=len(uniq_flops) // 10, replace=False).tolist())
    print(f"Total unique canonical flops: {len(uniq_flops)} | Held-out unseen flops: {len(holdout_flops)} (10.0%)")

    unseen_mask = np.isin(test_bkeys, list(holdout_flops))
    seen_mask = ~unseen_mask
    print(f"Test split: {seen_mask.sum():,} on seen flops | {unseen_mask.sum():,} on completely UNSEEN flops")

    # Filter 8M training records to STRICTLY EXCLUDE the 10% held-out flops
    raw_tr = np.array(train_mm[:9_000_000], copy=True)
    tr_bkeys = canonical_flop_keys(raw_tr["c"])
    keep = ~np.isin(tr_bkeys, list(holdout_flops))
    tr_recs = raw_tr[keep][:8_000_000]
    assert not np.any(np.isin(canonical_flop_keys(tr_recs["c"]), list(holdout_flops)))

    mode = "static"
    x_tr, y_tr = extract_chunk(tr_recs, mode)
    x_te, y_te = extract_chunk(test_recs, mode)
    mean = x_tr[:250_000].mean(axis=0, keepdims=True).astype(np.float32)
    std = x_tr[:250_000].std(axis=0, keepdims=True).astype(np.float32)
    inv_std = np.where(std > 1e-4, 1.0 / np.maximum(std, 0.25), 0.0).astype(np.float32)
    x_tr = (x_tr - mean) * inv_std
    x_te = (x_te - mean) * inv_std
    c_tr = tr_recs["c"].astype(np.int64)

    model = SwiGLUNet(360, width=256, depth=4, mult=2.0, out_dim=1, use_cards=True).to(device)
    ema = deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = 4096
    epochs = 4
    total_steps = epochs * ((len(x_tr) + bs - 1) // bs)
    step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(x_tr))
        for bi in range(0, len(x_tr), bs):
            idx = perm[bi:bi + bs]
            xb = torch.from_numpy(x_tr[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(y_tr[idx]).to(device, non_blocking=True)
            cb = torch.from_numpy(c_tr[idx]).to(device, non_blocking=True)
            prog = step / max(1, total_steps)
            lr = 1e-5 + 0.5 * (3e-3 - 1e-5) * (1.0 + math.cos(math.pi * prog))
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
                for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                    ep_p.mul_(d).add_(mp_p, alpha=1.0 - d)
            step += 1

    res_seen = evaluate_dataset(ema, x_te[seen_mask], y_te[seen_mask], test_recs[seen_mask], "l1_mse", True, device)
    res_unseen = evaluate_dataset(ema, x_te[unseen_mask], y_te[unseen_mask], test_recs[unseen_mask], "l1_mse", True, device)
    dt = time.time() - t0
    print(f"\n=== Board-Disjoint Generalization Audit ({dt:.1f}s) ===")
    print(f"  Seen canonical flops   (90%, n={seen_mask.sum():6,d}): MAE={res_seen['mae']*100:.4f}% RMSE={res_seen['rmse']*100:.4f}% P99={res_seen['p99']*100:.3f}%")
    print(f"  UNSEEN canonical flops (10%, n={unseen_mask.sum():6,d}): MAE={res_unseen['mae']*100:.4f}% RMSE={res_unseen['rmse']*100:.4f}% P99={res_unseen['p99']*100:.3f}%")
    print(f"  Generalization gap (Unseen - Seen): {(res_unseen['mae'] - res_seen['mae'])*100:+.4f}% ({res_unseen['mae']/res_seen['mae']:.3f}x)")

    out = {
        "n_unique_flops": int(len(uniq_flops)),
        "n_holdout_flops": int(len(holdout_flops)),
        "seen": res_seen,
        "unseen": res_unseen,
    }
    with open("/Users/felixubl/.gemini/antigravity/brain/a7b187f4-5254-4616-9cca-c5ba84ade732/scratch/runs/board_disjoint_audit.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
