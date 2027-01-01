"""End-to-end: a transformers Qwen3 / Llama model (random weights) with the stock rotary embedding
(apply_rotary_pos_emb) vs the one kernelized through `kernels` with this repository. Variants
alternate in every round. "free" skips rotary altogether: the most any rotary kernel could save.

    python dev/bench_e2e.py qwen3-0.6b            # eager
    python dev/bench_e2e.py qwen3-0.6b --compile  # both variants under torch.compile
"""
import argparse, json, logging, random, statistics as st, sys, time, types
from pathlib import Path

import torch
from kernels import LocalLayerRepository, Mode, kernelize, use_kernel_mapping
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
import build_local  # noqa: E402

logging.disable(logging.WARNING)
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["qwen3-0.6b", "llama-1b"]), ap.add_argument("--compile", action="store_true")
ap.add_argument("--rounds", type=int, default=6), ap.add_argument("--json")
args = ap.parse_args()
build_local.build()
common = dict(num_key_value_heads=8, max_position_embeddings=8192, tie_word_embeddings=True, attn_implementation="sdpa")
if args.model == "qwen3-0.6b":
    cfg = Qwen3Config(hidden_size=1024, intermediate_size=3072, num_hidden_layers=28, num_attention_heads=16, head_dim=128, vocab_size=151936, rope_theta=1e6, **common)
else:
    cfg = LlamaConfig(hidden_size=2048, intermediate_size=8192, num_hidden_layers=16, num_attention_heads=32, head_dim=64, vocab_size=128256, rope_theta=5e5, **common)
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).to("mps").eval()
rots = [m._kernel_funcs["rotary_pos_emb"] for m in model.modules() if hasattr(m, "_kernel_funcs")]
LOCAL = LocalLayerRepository(ROOT, layer_name="apply_rotary_transformers")


def forwards(repo, mode):
    """The bound forwards that `kernelize` installs, so variants can be swapped cheaply."""
    model.train(Mode.TRAINING in mode)
    with use_kernel_mapping({"rotary_pos_emb": {"mps": {mode: repo}}}, inherit_mapping=False):
        kernelize(model, mode=mode, device="mps")
    fs = [m.__dict__.get("forward") for m in rots]
    assert all(f is not None and "layers" in f.__func__.__module__ for f in fs), "not kernelized"
    return fs


def install(fs):
    for i, m in enumerate(rots):
        m.__dict__.pop("forward", None)
        if fs is not None: m.forward = fs[i]


def skip(self, q, k, cos, sin, unsqueeze_dim=1):
    return q, k


free = [types.MethodType(skip, m) for m in rots]
TR = {"stock": None, "kernel": forwards(LOCAL, Mode.TRAINING), "free": free}
INF = {"stock": None, "kernel": forwards(LOCAL, Mode.INFERENCE), "free": free}
model.eval()
sync = torch.mps.synchronize
torch.manual_seed(1)
ids = torch.randint(0, cfg.vocab_size, (2, 512), device="mps"); pids = ids.reshape(1, 1024)
call = {k: model for k in INF}
out = dict(model=args.model, rotary_calls=len(rots), compile=args.compile)

if args.compile:
    # One wrapper per variant, so each keeps its own compiled code.
    TR.pop("free"), INF.pop("free")
    def wrap():
        def f(**kw): return model(**kw)
        f.__code__ = f.__code__.replace(co_name="f")
        return torch.compile(f, fullgraph=True)
    call = {}


def train(k):
    model.train(); model.zero_grad(set_to_none=True); sync(); t = time.perf_counter()
    loss = call.get(k, model)(input_ids=ids, labels=ids, use_cache=False).loss; loss.backward(); sync()
    dt = (time.perf_counter() - t) * 1e3; last[k] = loss.item(); model.eval(); return dt


@torch.no_grad()
def fwd(k):
    sync(); t = time.perf_counter(); o = call.get(k, model)(input_ids=pids, use_cache=False, logits_to_keep=1).logits; sync()
    dt = (time.perf_counter() - t) * 1e3; last[k] = o.float().cpu(); return dt


@torch.no_grad()
def decode(k, n=48):
    c = {"cache": None}
    import inspect
    kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    o = model(input_ids=ids[:1], use_cache=True)
    for i in range(n + 3):
        if i == 3: sync(); t = time.perf_counter()
        past = getattr(o, "cache", None) or o.past_key_values
        o = model(input_ids=o.logits[:, -1:].argmax(-1), use_cache=True, **{kw: past})
    sync(); return (time.perf_counter() - t) * 1e3 / n


last = {}
def run(name, f, V, rounds):
    random.seed(0); T = {k: [] for k in V}; last.clear()
    if args.compile:
        call.update({k: wrap() for k in V})
        import torch._dynamo as d; d.reset()
    for r in range(rounds + 1):
        for k in random.sample(list(V), len(V)):
            install(V[k]); v = f(k)
            if r: T[k].append(v)
    install(None); s = {}
    for k in list(V)[1:]:
        p = sorted(100 * (a - b) / a for a, b in zip(T["stock"], T[k])); s[k] = [round(st.median(p), 2), round(p[0], 2), round(p[-1], 2)]
    out[name] = dict(ms={k: round(st.median(v), 2) for k, v in T.items()}, saving_pct_median_min_max=s)
    if name == "fwd_1x1024": out[name]["logit_maxdiff"] = (last["stock"] - last["kernel"]).abs().max().item()
    if name == "train_2x512": out[name]["loss"] = {k: last[k] for k in ("stock", "kernel")}
    print(args.model, "compiled" if args.compile else "eager", name, json.dumps(out[name]), flush=True)


run("fwd_1x1024", fwd, INF, args.rounds)
run("train_2x512", train, TR, args.rounds); model.zero_grad(set_to_none=True); torch.mps.empty_cache()
if not args.compile: run("decode_b1", decode, INF, args.rounds)
if args.json: Path(args.json).write_text(json.dumps(out, indent=1))
