#!/usr/bin/env python3
"""
Benchmark Apple M4 Pro GPU (PyTorch MPS fp16) batched inference throughput of our
flop equity neural models vs palmistry's 26M matchups/s Metal GPU exact 990-runout kernel.
"""

import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_flop import DATA_DIR, MODE_MAP, REC_DTYPE, SwiGLUNet, extract_chunk
from train_small_sweep import TinyCardMLP, CompactSwiGLU
from train_pareto_champions import MicroSwiGLU

PAR = "/Users/felixubl/.gemini/antigravity/brain/a7b187f4-5254-4616-9cca-c5ba84ade732/scratch/runs_pareto"
RUNS = "/Users/felixubl/.gemini/antigravity/brain/a7b187f4-5254-4616-9cca-c5ba84ade732/scratch/runs"


def load_pt_model(pt_path, device):
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict_fp32") or ck["state_dict"]
    spec = ck.get("spec") or ck["args"]
    mode = spec["mode"]
    _, d_in = MODE_MAP[mode]
    arch = spec["arch"]
    if arch == "micro_swiglu":
        m = MicroSwiGLU(ck["micro44_idx"], width=spec["width"], depth=spec["depth"], mult=spec.get("mult", 2.0))
    elif arch == "cswiglu":
        m = CompactSwiGLU(d_in, width=spec["width"], depth=spec["depth"], mult=spec.get("mult", 2.0))
    elif arch == "card_glu":
        m = TinyCardMLP(spec["hidden"], use_swiglu=True)
    else:
        m = SwiGLUNet(d_in, width=spec["width"], depth=spec["depth"], mult=spec.get("mult", 2.0),
                      out_dim=1, use_cards=True)
    m.load_state_dict(sd)
    m = m.to(device).eval().half()
    return m, mode, sum(p.numel() for p in m.parameters())


@torch.no_grad()
def bench_one(name, pt_path, test_recs, device, batch_size=65536, reps=30):
    m, mode, n_params = load_pt_model(pt_path, device)
    x_np, _ = extract_chunk(test_recs[:batch_size], mode)
    xb = torch.from_numpy(x_np).to(device).half()
    cb = torch.from_numpy(test_recs[:batch_size]["c"].astype(np.int64)).to(device)
    # Warmup
    for _ in range(5):
        _ = m(xb, cb)
    torch.mps.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = m(xb, cb)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    mps = (batch_size / med) / 1e6
    print(f"  {name:24s} | params={n_params:10,d} | MPS fp16 B={batch_size}: {mps:7.2f} M matchups/s ({med*1e3:6.2f} ms/batch)")
    return {"name": name, "params": n_params, "mps_fp16_M_per_s": mps}


def main():
    device = torch.device("mps")
    test_recs = np.fromfile(os.path.join(DATA_DIR, "test.bin"), dtype=REC_DTYPE, count=65536)
    models = [
        ("p01_nano_1kb_t1",     f"{PAR}/p01_nano_1kb_t1.pt", 65536),
        ("p02_tiny_4kb_t1",     f"{PAR}/p02_tiny_4kb_t1.pt", 65536),
        ("p04_micro_16kb_t1",   f"{PAR}/p04_micro_16kb_t1.pt", 65536),
        ("p06_l1_64kb_cards",   f"{PAR}/p06_l1_64kb_cards.pt", 65536),
        ("p08_l1_64kb_full",    f"{PAR}/p08_l1_64kb_full.pt", 65536),
        ("p10_l1_128kb_full",   f"{PAR}/p10_l1_128kb_full.pt", 65536),
        ("p12_l2_512kb_full",   f"{PAR}/p12_l2_512kb_full.pt", 65536),
        ("champ_static_v2",     f"{RUNS}/champ_static_v2.pt", 16384),
        ("champ_full_v2",       f"{RUNS}/champ_full_v2.pt", 16384),
    ]
    if os.path.exists(f"{RUNS}/champ_full_xl.pt"):
        models.append(("champ_full_xl", f"{RUNS}/champ_full_xl.pt", 16384))
    res = []
    print("=== Apple M4 Pro GPU (MPS fp16) Batched Neural Forward Throughput ===")
    print("    (Compare: Metal GPU exact 990-runout kernel = 26.0 M matchups/s)\n")
    for name, path, bs in models:
        res.append(bench_one(name, path, test_recs, device, batch_size=bs))
    with open(f"{RUNS}/gpu_ml_bench.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
