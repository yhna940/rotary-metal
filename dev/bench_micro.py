"""Micro benchmark: this kernel vs transformers' eager apply_rotary_pos_emb and torch.compile of it,
on the q/k shapes of qwen3-0.6b and llama-1b. Variants alternate within every round.

    python dev/bench_micro.py --json bench/micro_torch216.json
"""
import argparse, json, statistics as st, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dev"), str(ROOT / "tests")]
import build_local  # noqa: E402
from test_rotary import eager, qk, rope  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json"), ap.add_argument("--rounds", type=int, default=9), ap.add_argument("--dtypes", nargs="+", default=["bfloat16", "float32"])
args = ap.parse_args()
k = build_local.load_kernel()
sync, out = torch.mps.synchronize, []
MODELS = {"qwen3-0.6b": (16, 8, 128), "llama-1b": (32, 8, 64)}
CASES = [("decode", 1, 1), ("decode b8", 8, 1), ("fwd 1x1024", 1, 1024), ("train 2x512", 2, 512), ("4x2048", 4, 2048)]


def ms(f, n):
    sync(); t = time.perf_counter()
    for _ in range(n): f()
    sync(); return (time.perf_counter() - t) / n * 1e3


for dt in (getattr(torch, d) for d in args.dtypes):
    for model, (H, Hk, D) in MODELS.items():
        for case, B, S in CASES:
            torch.compiler.reset()  # else dynamo hits its recompile limit and silently runs eager
            q, kk = qk(B, S, H, Hk, D, dt)
            cos, sin = rope(B, S, D, dt)
            c = torch.compile(eager)
            gq, gk = torch.randn(q.shape, device="mps", dtype=dt), torch.randn(kk.shape, device="mps", dtype=dt)
            qg, kg = q.clone().requires_grad_(), kk.clone().requires_grad_()

            def fwd(f):
                def run():
                    with torch.no_grad(): f(q, kk, cos, sin)
                return run

            def fb(f):
                def run(): torch.autograd.grad(f(qg, kg, cos, sin), (qg, kg), (gq, gk))
                return run

            V = {"fwd": {"ours": fwd(k.apply_rotary_pos_emb), "eager": fwd(eager), "compile": fwd(c)},
                 "fwd+bwd": {"ours": fb(k.apply_rotary_pos_emb), "eager": fb(eager), "compile": fb(c)}}
            for kind, fs in V.items():
                for f in fs.values(): ms(f, 5)
                r = {a: [] for a in fs}
                for i in range(args.rounds):
                    for a in (list(fs) if i % 2 else list(fs)[::-1]): r[a].append(ms(fs[a], 50 if S == 1 else 10))
                r = {a: st.median(v) for a, v in r.items()}
                out.append(dict(dtype=str(dt)[6:], model=model, case=case, shape=[B, S, H, Hk, D], kind=kind, ms=r))
                print(f"{str(dt)[6:]:8s} {model:10s} {case:11s} {kind:7s} " + "  ".join(f"{a} {v:.4f}" for a, v in r.items())
                      + "  | vs " + "  ".join(f"{a} {v / r['ours']:.2f}x" for a, v in r.items() if a != "ours"), flush=True)
if args.json:
    Path(args.json).parent.mkdir(exist_ok=True); Path(args.json).write_text(json.dumps(out, indent=1))
