import pytest
import torch
import torch.nn as nn

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def eager(q, k, cos, sin, unsqueeze_dim=1):
    """transformers' apply_rotary_pos_emb (109 of the 116 models mapped to `rotary_pos_emb`)."""
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def eager_fp32(q, k, cos, sin, unsqueeze_dim=1):
    """The esm / modernbert / hunyuan_vl variant: math in fp32, cast back."""
    qe, ke = eager(q.float(), k.float(), cos.float(), sin.float(), unsqueeze_dim)
    return qe.to(q.dtype), ke.to(k.dtype)


def eager_half_cos(q, k, cos, sin, unsqueeze_dim=1):
    """The gpt_oss variant: cos and sin have half the head dim."""
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)

    def f(x):
        a, b = torch.chunk(x, 2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    return f(q), f(k)


def rope(B, S, D, dtype, half=False, seed=0, scale=1.0):
    """cos and sin as transformers' RotaryEmbedding builds them, for positions up to 4096."""
    g = torch.Generator().manual_seed(seed)
    pos = torch.randint(0, 4096, (B, S), generator=g).float()
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2).float() / D))
    f = pos[..., None] * inv
    emb = f if half else torch.cat((f, f), dim=-1)
    return (emb.cos() * scale).to("mps", dtype), (emb.sin() * scale).to("mps", dtype)


def qk(B, S, H, Hk, D, dtype, layout="bshd", seed=0):
    """q and k as the attention layers make them: a [B, S, H, D] projection, transposed."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, S, H, D, generator=g).to("mps", dtype)
    k = torch.randn(B, S, Hk, D, generator=g).to("mps", dtype)
    if layout == "bshd":
        return q.transpose(1, 2), k.transpose(1, 2)
    return q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous()


def f64(t):
    return t.detach().cpu().double()


def err(a, ref):
    return (f64(a) - ref).abs().max().item()


def check(ours, theirs, ref, what):
    """Ours may not be further from the fp64 result than eager, beyond one unit of rounding."""
    for o, t, r in zip(ours, theirs, ref):
        assert o.dtype == t.dtype and o.shape == t.shape, what
        ulp = torch.finfo(o.dtype).eps * r.abs().max().item()
        assert err(o, r) <= max(err(t, r), 0) + ulp, f"{what}: {err(o, r):.2e} vs eager {err(t, r):.2e}"


SHAPES = [  # B, S, H, Hk, D
    (1, 1, 16, 8, 128),   # decode, qwen3 GQA
    (3, 1, 32, 8, 64),    # batched decode, llama GQA
    (2, 7, 4, 4, 64),     # odd sequence, MHA
    (1, 257, 16, 8, 128),
    (2, 512, 16, 8, 128),
    (2, 33, 8, 1, 64),    # MQA
    (1, 5, 2, 2, 32),
    (2, 9, 6, 2, 80),
    (2, 6, 4, 2, 40),     # R = 20: the 4-wide vector path
]


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("layout", ["bshd", "contiguous"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_fwd_bwd(rot, shape, layout, dtype):
    B, S, H, Hk, D = shape
    q, k = qk(B, S, H, Hk, D, dtype, layout)
    cos, sin = rope(B, S, D, dtype)
    gq, gk = torch.randn(q.shape, device="mps", dtype=dtype), torch.randn(k.shape, device="mps", dtype=dtype)
    outs, grads = [], []
    for f in (rot.apply_rotary_pos_emb, eager):
        a, b = q.clone().requires_grad_(), k.clone().requires_grad_()
        y = f(a, b, cos, sin)
        outs.append(y)
        grads.append(torch.autograd.grad(y, (a, b), (gq, gk)))
    # The output keeps the memory layout of q and k, like eager.
    for o, t in zip(outs[0], outs[1]):
        assert [st for st, n in zip(o.stride(), o.shape) if n > 1] == [st for st, n in zip(t.stride(), t.shape) if n > 1]
    qd, kd, cd, sd = f64(q), f64(k), f64(cos), f64(sin)
    check(outs[0], outs[1], eager(qd, kd, cd, sd), "forward")
    # Exact gradients: rotate the output gradients by the negative angle.
    ref = eager(f64(gq), f64(gk), cd, -sd)
    check(grads[0], grads[1], ref, "backward")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_fp32_cos(rot, dtype):
    """Under autocast cos and sin can be fp32 while q and k are half: the output is fp32, like `q * cos`."""
    q, k = qk(2, 9, 4, 2, 64, dtype)
    cos, sin = rope(2, 9, 64, torch.float32)
    a, b = q.clone().requires_grad_(), k.clone().requires_grad_()
    ours = rot.apply_rotary_pos_emb(a, b, cos, sin)
    theirs = eager(q, k, cos, sin)
    check(ours, theirs, eager(f64(q), f64(k), f64(cos), f64(sin)), "forward")
    (ours[0].sum() + ours[1].sum()).backward()
    assert a.grad.dtype == dtype and b.grad.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_variants(rot, dtype):
    """The other transformers variants mapped to `rotary_pos_emb`."""
    q, k = qk(2, 11, 8, 2, 64, dtype)
    cos, sin = rope(2, 11, 64, dtype)
    ref = eager(f64(q), f64(k), f64(cos), f64(sin))
    check(rot.apply_rotary_pos_emb(q, k, cos, sin), eager_fp32(q, k, cos, sin), ref, "fp32 variant")
    hc, hs = rope(2, 11, 64, dtype, half=True)
    ref = eager_half_cos(f64(q), f64(k), f64(hc), f64(hs))
    check(rot.apply_rotary_pos_emb(q, k, hc, hs), eager_half_cos(q, k, hc, hs), ref, "half cos (gpt_oss)")


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_unsqueeze_dim_2(rot, dtype):
    """unsqueeze_dim=2: q and k in [B, S, H, D]."""
    q, k = (t.transpose(1, 2) for t in qk(2, 13, 8, 2, 64, dtype))
    cos, sin = rope(2, 13, 64, dtype)
    ours = rot.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    check(ours, eager(q, k, cos, sin, 2), eager(f64(q), f64(k), f64(cos), f64(sin), 2), "unsqueeze_dim=2")


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_broadcast_batch(rot, dtype):
    """cos and sin with batch 1 (one set of positions for the whole batch)."""
    q, k = qk(3, 10, 4, 2, 64, dtype)
    cos, sin = rope(1, 10, 64, dtype)
    check(rot.apply_rotary_pos_emb(q, k, cos, sin), eager(q, k, cos, sin), eager(f64(q), f64(k), f64(cos), f64(sin)), "bcast")


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rot_dim", [16, 24, 32, 64])
def test_partial_rotary_phi(rot, dtype, rot_dim):
    """phi / mellum style: rotary on a strided slice of the head dim, the rest passed through."""
    q, k = qk(2, 17, 8, 8, 80, dtype)
    cos, sin = rope(2, 17, rot_dim, dtype)
    gq, gk = torch.randn(q.shape, device="mps", dtype=dtype), torch.randn(k.shape, device="mps", dtype=dtype)

    def run(f, q, k, cos, sin, gq, gk):
        a, b = q.clone().requires_grad_(), k.clone().requires_grad_()
        qr, kr = f(a[..., :rot_dim], b[..., :rot_dim], cos, sin)
        y = torch.cat((qr, a[..., rot_dim:]), -1), torch.cat((kr, b[..., rot_dim:]), -1)
        return y, torch.autograd.grad(y, (a, b), (gq, gk))

    (yo, go), (ye, ge) = run(rot.apply_rotary_pos_emb, q, k, cos, sin, gq, gk), run(eager, q, k, cos, sin, gq, gk)
    yr, gr = run(eager, *map(f64, (q, k, cos, sin, gq, gk)))
    check(yo, ye, yr, "forward")
    check(go, ge, gr, "backward")


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("R", [8, 12, 16, 32])
def test_apply_rotary_pass_through(rot, dtype, R):
    """apply_rotary: rotates the first 2R entries, copies the rest."""
    x = torch.randn(3, 7, 4, 64, device="mps").to(dtype)
    f = torch.randn(3, 7, 1, R, device="mps")
    cos, sin = f.cos().to(dtype), f.sin().to(dtype)
    y = rot.apply_rotary(x, cos, sin)
    xd, cd, sd = f64(x), f64(cos), f64(sin)
    a, b = xd[..., :R], xd[..., R : 2 * R]
    ref = torch.cat((a * cd - b * sd, b * cd + a * sd, xd[..., 2 * R :]), -1)
    assert err(y, ref) <= torch.finfo(dtype).eps * ref.abs().max().item()
    assert torch.equal(y[..., 2 * R :], x[..., 2 * R :])
    y3 = rot.apply_rotary(x[0], cos[0], sin[0])  # fewer dims
    assert torch.equal(y3, y[0])


def test_partial_grads(rot):
    """Gradient for q only, and an unused k output."""
    q, k = qk(2, 5, 4, 2, 64, torch.float32)
    cos, sin = rope(2, 5, 64, torch.float32)
    for f in (rot.apply_rotary_pos_emb, eager):
        a = q.clone().requires_grad_()
        oq, ok = f(a, k, cos, sin)
        assert not ok.requires_grad
        g1 = torch.autograd.grad(oq.square().sum(), a)[0]
        a = q.clone().requires_grad_()
        b = k.clone().requires_grad_()
        oq, ok = f(a, b, cos, sin)
        g2 = torch.autograd.grad(ok.sum(), (a, b), allow_unused=True)
        if f is eager:
            assert torch.allclose(g1, ref1, atol=1e-6) and torch.allclose(g2[1], ref2, atol=1e-6)
            assert g2[0] is None or torch.count_nonzero(g2[0]) == 0
        else:
            ref1, ref2 = g1, g2[1]


def test_double_backward(rot):
    q, k = qk(2, 5, 4, 2, 64, torch.float32)
    cos, sin = rope(2, 5, 64, torch.float32)
    res = []
    for f in (rot.apply_rotary_pos_emb, eager):
        a, b = q.clone().requires_grad_(), k.clone().requires_grad_()
        oq, ok = f(a, b, cos, sin)
        ga, gb = torch.autograd.grad(oq.pow(3).sum() + ok.pow(3).sum(), (a, b), create_graph=True)
        res.append(torch.autograd.grad((ga * gb.mean()).sum(), (a, b)))
    for x, y in zip(*res):
        assert torch.allclose(x, y, rtol=1e-4, atol=1e-4)


def test_errors(rot):
    q, k = qk(1, 3, 2, 2, 64, torch.float32)
    cos, sin = rope(1, 3, 64, torch.float32)
    with pytest.raises(RuntimeError, match="not supported"):
        rot.apply_rotary_pos_emb(q.requires_grad_(), k, cos.requires_grad_(), sin)
    with pytest.raises(RuntimeError, match="same dtype"):
        rot.apply_rotary_pos_emb(q.detach(), k.half(), cos.detach(), sin)
    with pytest.raises(RuntimeError):
        rot.apply_rotary_pos_emb(q.detach().cpu(), k.cpu(), cos.detach().cpu(), sin.cpu())


def test_empty(rot):
    q, k = qk(2, 0, 4, 2, 64, torch.float16)
    cos, sin = rope(2, 0, 64, torch.float16)
    oq, ok = rot.apply_rotary_pos_emb(q, k, cos, sin)
    assert oq.shape == q.shape and ok.shape == k.shape


def test_opcheck(rot):
    q, k = qk(2, 5, 4, 2, 64, torch.float32)
    cos, sin = rope(2, 5, 64, torch.float32)
    c, s = cos.unsqueeze(1)[..., :32], sin.unsqueeze(1)[..., :32]
    ops = rot.functions.ops
    # test_autograd_registration is not implemented for mps in torch 2.16.
    utils = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    torch.library.opcheck(ops.rotary.default, (q.requires_grad_(), k.requires_grad_(), c, s), test_utils=utils)
    torch.library.opcheck(ops.rotary.default, (q.detach(), k.detach(), c, s, True, torch.float16), test_utils=utils)


class Block(nn.Module):
    def __init__(self, f, H=4, Hk=2, D=64):
        super().__init__()
        self.q, self.k, self.f, self.H, self.Hk, self.D = nn.Linear(64, H * D), nn.Linear(64, Hk * D), f, H, Hk, D

    def forward(self, x, cos, sin):
        B, S, _ = x.shape
        q = self.q(x).view(B, S, self.H, self.D).transpose(1, 2)
        k = self.k(x).view(B, S, self.Hk, self.D).transpose(1, 2)
        q, k = self.f(q, k, cos, sin)
        return (q @ k.repeat_interleave(self.H // self.Hk, 1).transpose(-1, -2)).tanh()


@pytest.mark.parametrize("backend", ["inductor", "aot_eager"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_compile_fullgraph(rot, backend, dynamic):
    torch.compiler.reset()
    torch.manual_seed(0)
    m = Block(rot.apply_rotary_pos_emb).to("mps")
    c = torch.compile(m, fullgraph=True, backend=backend, dynamic=dynamic)
    for S in (7, 19):
        x = torch.randn(2, S, 64, device="mps")
        cos, sin = rope(2, S, 64, torch.float32)
        res = []
        for f in (m, c):
            m.zero_grad()
            y = f(x, cos, sin)
            y.square().sum().backward()
            res.append([y.detach(), *(p.grad.clone() for p in m.parameters())])
        for a, b in zip(*res):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)
    assert torch._dynamo.explain(m)(x, cos, sin).graph_break_count == 0


def test_kernelize_transformers(rot):
    """The layer passes `kernels` validation and replaces rotary in a real Qwen3 model."""
    from pathlib import Path

    from kernels import LocalLayerRepository, Mode, kernelize, use_kernel_mapping
    from transformers import AutoModelForCausalLM, Qwen3Config

    repo = LocalLayerRepository(Path(__file__).resolve().parent.parent, layer_name="apply_rotary_transformers")
    cfg = Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=32, vocab_size=97)
    ids = torch.randint(0, 97, (2, 11), device="mps")
    for mode in (Mode.INFERENCE, Mode.TRAINING, Mode.INFERENCE | Mode.TORCH_COMPILE, Mode.TRAINING | Mode.TORCH_COMPILE):
        torch.compiler.reset()
        torch.manual_seed(0)
        stock = AutoModelForCausalLM.from_config(cfg).to("mps")
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_config(cfg).to("mps")
        stock.train(Mode.TRAINING in mode), m.train(Mode.TRAINING in mode)
        with use_kernel_mapping({"rotary_pos_emb": {"mps": {mode: repo}}}, inherit_mapping=False):
            m = kernelize(m, mode=mode, device="mps")
        fs = [a._kernel_funcs["rotary_pos_emb"].forward for a in m.modules() if hasattr(a, "_kernel_funcs")]
        assert len(fs) == 2 and all("rotary_metal" in f.__func__.__module__ for f in fs), fs
        f = torch.compile(m, fullgraph=True) if Mode.TORCH_COMPILE in mode else m
        a, b = f(input_ids=ids, labels=ids), stock(input_ids=ids, labels=ids)
        assert torch.allclose(a.logits, b.logits, rtol=1e-4, atol=1e-4), mode
        if Mode.TRAINING in mode:
            a.loss.backward(), b.loss.backward()
            for p, r in zip(m.parameters(), stock.parameters()):
                assert torch.allclose(p.grad, r.grad, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("case", ["D36", "offset", "cos_per_head", "cos_strided"])
def test_generic_path(rot, dtype, case):
    """Layouts the vectorized path does not take: R not a multiple of 4, a misaligned start,
    cos and sin that differ per head, cos and sin with a strided last dim."""
    B, S, H, Hk, D = 2, 9, 4, 2, 36 if case == "D36" else 64
    half = D // 2
    q, k = qk(B, S, H, Hk, D, dtype)
    if case == "offset":
        big = torch.randn(B, S, H * D + 1, device="mps").to(dtype)
        q = big[..., 1:].view(B, S, H, D).transpose(1, 2)
        assert q.storage_offset() % 4
    if case == "cos_per_head":
        k = k.repeat_interleave(H // Hk, 1)
        cos, sin = (t.view(B, H, S, D) for t in rope(B * H, S, D, dtype, seed=3))
        ours = rot.functions.ops.rotary(q, k, cos[..., :half], sin[..., :half])
        ref = [x * cos + rotate_half(x) * sin for x in (q, k)]
        exact = [x * f64(cos) + rotate_half(x) * f64(sin) for x in (f64(q), f64(k))]
        return check(ours, ref, exact, case)
    cos, sin = rope(B, S, D, dtype)
    if case == "cos_strided":
        c2, s2 = (t.unsqueeze(1)[..., :half].repeat_interleave(2, -1) for t in (cos, sin))
        ours = rot.functions.ops.rotary(q, k, c2[..., ::2], s2[..., ::2])
    else:
        ours = rot.apply_rotary_pos_emb(q, k, cos, sin)
    check(ours, eager(q, k, cos, sin), eager(f64(q), f64(k), f64(cos), f64(sin)), case)
