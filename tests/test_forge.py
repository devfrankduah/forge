"""
Tests for Forge. The core guarantees:
  - the LoRA gradients are mathematically correct (gradient-checked),
  - fine-tuning changes ONLY the adapters (the base is provably frozen),
  - a LoRA fine-tune actually reduces loss on a new task,
  - the parameter accounting is honest.

Run:  python -m pytest tests/ -q     (or: python tests/test_forge.py)
Self-contained: no external dependency, just run it (NumPy only).
"""

import json
import math
import os
import pickle
import re
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

# The vendored float32 base transformer trips SPURIOUS RuntimeWarnings
# ("divide by zero / overflow / invalid value encountered in matmul") from the
# SIMD matmul kernel on some platforms (seen on numpy 2.0 / macOS). A matmul has
# no division, so "divide by zero in matmul" cannot be a real error: these are
# leaked floating-point status flags, not bad values. Real numerical health is
# still checked by the gradient checks and explicit np.isfinite assertions
# below, so we silence ONLY this specific, provably-spurious message (never
# RuntimeWarnings in general).
warnings.filterwarnings("ignore", message=r".*encountered in matmul",
                        category=RuntimeWarning)

from forge.backbone.model import GPT
from forge.backbone.data import CharDataset
from forge.backbone.optimizer import Adam
from forge.backbone.gradcheck import numerical_grad, rel_error
from forge.backbone.attention import SelfAttentionHead
from forge.backbone.tensor_ops import CrossEntropy

from experiments import gpt2_lora, seed_spread
from forge.lora import LoRALinear
from forge.adapt import (LoRAHead, apply_lora, base_unchanged, count_params,
                         lora_params_and_grads, snapshot_base)


# ---------------------------------------------------------------------------
# LoRALinear gradients (the core correctness guarantee)
# ---------------------------------------------------------------------------

def _mk_lora(seed=1):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    lora = LoRALinear(W, rank=2, alpha=4.0, seed=seed)
    lora.A = lora.A.astype(np.float64)
    lora.B = (rng.standard_normal((2, 5)) * 0.1)   # nonzero B for a real check
    return lora, W

def test_lora_input_gradient():
    lora, _ = _mk_lora()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4, 6)).astype(np.float64)
    w = rng.standard_normal((2, 4, 5))
    def f(xx): return float(np.sum(lora.forward(xx) * w))
    lora.forward(x); dx = lora.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4

def test_lora_adapter_gradients():
    lora, _ = _mk_lora()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4, 6)).astype(np.float64)
    w = rng.standard_normal((2, 4, 5))
    A0 = lora.A.copy(); B0 = lora.B.copy()
    def fA(AA):
        lora.A = AA; return float(np.sum(lora.forward(x) * w))
    lora.forward(x); lora.backward(w)
    assert rel_error(lora.dA, numerical_grad(fA, A0.copy())) < 1e-4
    lora.A = A0
    def fB(BB):
        lora.B = BB; return float(np.sum(lora.forward(x) * w))
    lora.forward(x); lora.backward(w)
    assert rel_error(lora.dB, numerical_grad(fB, B0.copy())) < 1e-4

def test_lora_zero_init_is_noop():
    # B initialized to zero => adapted layer equals the base layer at start
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    lora = LoRALinear(W, rank=2, alpha=4.0)
    x = rng.standard_normal((3, 6)).astype(np.float64)
    assert np.allclose(lora.forward(x), x @ W)

def test_lora_merged_weight_matches_forward():
    # merging the adapter into W should reproduce the adapter's forward exactly
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    lora = LoRALinear(W, rank=2, alpha=4.0, seed=2)
    lora.B = rng.standard_normal((2, 5)) * 0.1
    x = rng.standard_normal((3, 6)).astype(np.float64)
    merged = lora.merged_weight()
    assert np.allclose(lora.forward(x), x @ merged)


# ---------------------------------------------------------------------------
# LoRAHead (attention adapter) gradients
# ---------------------------------------------------------------------------

def test_lora_head_gradients():
    rng = np.random.default_rng(0)
    C, hd = 8, 8
    base = SelfAttentionHead(C, hd, rng)
    base.Wq = base.Wq.astype(np.float64); base.Wk = base.Wk.astype(np.float64); base.Wv = base.Wv.astype(np.float64)
    head = LoRAHead(base, rank=2, alpha=4.0, seed=1)
    for a in ("Aq", "Bq", "Av", "Bv"):
        setattr(head, a, getattr(head, a).astype(np.float64))
    head.Bq = rng.standard_normal(head.Bq.shape) * 0.1
    head.Bv = rng.standard_normal(head.Bv.shape) * 0.1
    x = rng.standard_normal((2, 5, C)).astype(np.float64)
    w = rng.standard_normal((2, 5, hd))
    def fx(xx): return float(np.sum(head.forward(xx) * w))
    head.forward(x); dx = head.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    for a in ("Aq", "Bq", "Av", "Bv"):
        P0 = getattr(head, a).copy()
        def fP(PP, a=a):
            setattr(head, a, PP); return float(np.sum(head.forward(x) * w))
        head.forward(x); head.backward(w)
        assert rel_error(getattr(head, "d" + a), numerical_grad(fP, P0.copy())) < 1e-4
        setattr(head, a, P0)


def test_adapted_heads_keep_the_biases_of_a_head_that_has_them():
    # glassbox's GPT-2 has them, and an adapter that dropped them would change its answers.
    from forge.adapt import DoRAHead
    rng = np.random.default_rng(0)
    base = SelfAttentionHead(8, 4, rng)
    base.Wq, base.Wk, base.Wv = (rng.standard_normal((8, 4)) for _ in range(3))
    base.bias, (base.bq, base.bk, base.bv) = True, rng.standard_normal((3, 4))
    x, w = rng.standard_normal((2, 5, 8)), rng.standard_normal((2, 5, 4))
    q, k, v = x @ base.Wq + base.bq, x @ base.Wk + base.bk, x @ base.Wv + base.bv
    weights = np.exp(q @ k.transpose(0, 2, 1) / 2) * np.tril(np.ones((5, 5)))
    for Head in (LoRAHead, DoRAHead):
        head = Head(base, rank=2, alpha=4.0)
        assert np.allclose(head.forward(x), weights / weights.sum(-1, keepdims=True) @ v, atol=1e-6)
        assert np.allclose(head.k, k)       # a bias on k cancels in the softmax, so the output can't show it
        head.Bq, head.Bv = rng.standard_normal((2, 2, 4)) * 0.1
        for name in ("Aq", "Av"):
            setattr(head, name, getattr(head, name).astype(np.float64))
        head.forward(x)
        dx, dAq, dAv = head.backward(w), head.dAq, head.dAv
        assert rel_error(dx, numerical_grad(lambda new: float(np.sum(head.forward(new) * w)), x.copy())) < 1e-4
        for name, ours in (("Aq", dAq), ("Av", dAv)):
            def loss(new, name=name):
                setattr(head, name, new)
                return float(np.sum(head.forward(x) * w))
            assert rel_error(ours, numerical_grad(loss, getattr(head, name).copy())) < 1e-4


# ---------------------------------------------------------------------------
# The fine-tuning workflow: frozen base, real adaptation, honest counts
# ---------------------------------------------------------------------------

def _tiny_base(vocab, seed=0, arch="gpt2"):
    return GPT(vocab_size=vocab, d_model=32, n_heads=2, n_layers=2,
               block_size=16, seed=seed, arch=arch)


def test_base_unchanged_catches_a_write_and_a_swapped_copy():
    ds = CharDataset("the cat sat on the mat and the dog ran " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    x, y = ds.get_batch(4, np.random.default_rng(0)); m.forward(x, y); m.backward()
    snapshot = snapshot_base(m)
    assert len(snapshot) == len(m.params_and_grads())
    apply_lora(m, rank=2, alpha=4.0)
    assert base_unchanged(m, snapshot)                # the adapters share every base array
    head = m.blocks[0].attn.heads[0]
    original = head.Wq
    head.Wq = original + np.float32(1e-3)             # a changed copy, the original untouched
    assert not base_unchanged(m, snapshot)
    head.Wq = original
    m.blocks[1].ln1.gamma[0] += 1.0                   # a write in place
    assert not base_unchanged(m, snapshot)

def test_apply_lora_swaps_heads():
    ds = CharDataset("the cat sat on the mat " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=2, alpha=4.0)
    from forge.adapt import LoRAHead as LH
    assert all(isinstance(h, LH) for blk in m.blocks for h in blk.attn.heads)

def test_finetune_leaves_base_frozen():
    ds = CharDataset("the cat sat on the mat and the dog ran " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    # pretrain briefly
    rng = np.random.default_rng(0); opt = Adam(lr=3e-3)
    for _ in range(20):
        x, y = ds.get_batch(16, rng); m.forward(x, y); m.backward()
        opt.step(m.params_and_grads())
    base = snapshot_base(m)
    apply_lora(m, rank=2, alpha=4.0)
    opt2 = Adam(lr=5e-3)
    for _ in range(30):
        x, y = ds.get_batch(16, rng); m.forward(x, y); m.backward()
        opt2.step(lora_params_and_grads(m))   # only adapters
    # every base weight identical; adapters moved
    assert base_unchanged(m, base)
    assert not np.allclose(m.blocks[0].attn.heads[0].Bq, 0)

def test_lora_finetune_reduces_loss():
    ds = CharDataset("to be or not to be that is the question " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=4, alpha=8.0)
    rng = np.random.default_rng(0); opt = Adam(lr=5e-3)
    losses = []
    for _ in range(120):
        x, y = ds.get_batch(16, rng); _, l = m.forward(x, y); m.backward()
        opt.step(lora_params_and_grads(m)); losses.append(float(l))
    assert losses[-1] < losses[0] * 0.7

def test_param_count_is_small_fraction():
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=2, alpha=4.0)
    trainable, total = count_params(m)
    assert 0 < trainable < total          # adapters are a strict subset
    assert trainable == sum(h.n_trainable() for blk in m.blocks for h in blk.attn.heads)

def test_lora_works_on_llama_arch():
    # adapters must also work when the base uses RoPE/RMSNorm/SwiGLU
    ds = CharDataset("to be or not to be " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size, arch="llama")
    apply_lora(m, rank=2, alpha=4.0)
    rng = np.random.default_rng(0); opt = Adam(lr=5e-3)
    losses = []
    for _ in range(80):
        x, y = ds.get_batch(16, rng); _, l = m.forward(x, y); m.backward()
        opt.step(lora_params_and_grads(m)); losses.append(float(l))
    assert np.isfinite(losses[-1]) and losses[-1] < losses[0]


def test_param_count_total_is_complete():
    # Regression: the total must include MLP + norm params, not just attention.
    # A wrong total silently misreports LoRA's efficiency.
    ds = CharDataset("the cat sat " * 20, block_size=16)
    for arch in ("gpt2", "llama"):
        m = _tiny_base(ds.vocab_size, arch=arch)
        apply_lora(m, rank=2, alpha=4.0)
        trainable, total = count_params(m)

        # independent full recount
        def nsz(n):
            return n.gamma.size + (n.beta.size if hasattr(n, "beta") else 0)
        true_total = m.tok_emb.size
        if m.pos_emb is not None:
            true_total += m.pos_emb.size
        if getattr(m, "Wout", None) is not None:
            true_total += m.Wout.size
        true_total += nsz(m.ln_f)
        for blk in m.blocks:
            for h in blk.attn.heads:
                true_total += h.Wq.size + h.Wk.size + h.Wv.size
            true_total += blk.attn.Wo.size + nsz(blk.ln1) + nsz(blk.ln2)
            true_total += sum(getattr(blk.ff, a).size for a in
                              ("W1", "b1", "W2", "b2", "Wg", "Wu", "Wd")
                              if hasattr(blk.ff, a))
        assert total == true_total, f"{arch}: total {total} != true {true_total}"

        # and the biases in attention, if the model has them
        for blk in m.blocks:
            blk.attn.bias, blk.attn.bo = True, np.zeros(32)
            for h in blk.attn.heads:
                h.bias, h.bq, h.bk, h.bv = True, np.zeros(16), np.zeros(16), np.zeros(16)
        assert count_params(m) == (trainable, true_total + 2 * (32 + 2 * 3 * 16))



# ---------------------------------------------------------------------------
# DoRA (Weight-Decomposed LoRA, 2024)
# ---------------------------------------------------------------------------

def test_dora_gradients():
    from forge.dora import DoRALinear
    rng = np.random.default_rng(0)
    IN, OUT, R = 6, 5, 2
    W = rng.standard_normal((IN, OUT)).astype(np.float64)
    x = rng.standard_normal((2, 4, IN)).astype(np.float64)
    w = rng.standard_normal((2, 4, OUT))
    d = DoRALinear(W, rank=R, alpha=4.0, seed=1)
    d.A = d.A.astype(np.float64); d.B = rng.standard_normal((R, OUT)) * 0.1; d.m = d.m.astype(np.float64)
    def fx(xx): return float(np.sum(d.forward(xx) * w))
    d.forward(x); dx = d.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    for name in ("A", "B", "m"):
        P0 = getattr(d, name).copy()
        def fP(PP, name=name):
            setattr(d, name, PP); return float(np.sum(d.forward(x) * w))
        d.forward(x); d.backward(w)
        assert rel_error(getattr(d, "d" + name), numerical_grad(fP, P0.copy())) < 1e-4
        setattr(d, name, P0)

def test_dora_detach_norm_holds_the_lengths_constant():
    from forge.dora import DoRALinear
    rng = np.random.default_rng(0)
    W, B = rng.standard_normal((6, 5)), rng.standard_normal((2, 5))
    x, w = rng.standard_normal((2, 4, 6)), rng.standard_normal((2, 4, 5))
    full, held = (DoRALinear(W, rank=2, alpha=4.0, seed=1, detach_norm=detach) for detach in (False, True))
    for d in (full, held):
        d.A, d.B, d.m = d.A.astype(np.float64), B, rng.uniform(0.5, 3, 5) if d is full else full.m
    assert np.array_equal(full.forward(x), held.forward(x))
    assert np.array_equal(full.backward(w), held.backward(w)) and np.array_equal(full.dm, held.dm)
    lengths = held.norm

    def output(A, B):
        return float(np.sum(x @ (held.m * (W + held.scaling * A @ B) / lengths) * w))
    assert rel_error(held.dA, numerical_grad(lambda A: output(A, B), held.A.copy())) < 1e-4
    assert rel_error(held.dB, numerical_grad(lambda B: output(held.A, B), B.copy())) < 1e-4
    assert rel_error(held.dA, full.dA) > 0.01 and rel_error(held.dB, full.dB) > 0.01

def test_dora_head_detach_norm_holds_the_lengths_constant():
    from forge import dora
    from forge.adapt import DoRAHead
    rng = np.random.default_rng(0)
    base = SelfAttentionHead(8, 8, rng)
    base.Wq, base.Wk, base.Wv = (rng.standard_normal((8, 8)) for _ in range(3))
    head = DoRAHead(base, rank=2, alpha=4.0, detach_norm=True)
    for part in "qv":
        setattr(head, "A" + part, rng.standard_normal((8, 2)))
        setattr(head, "B" + part, rng.standard_normal((2, 8)))
        setattr(head, "m" + part, rng.uniform(0.5, 3, 8))
    x, w = rng.standard_normal((2, 5, 8)), rng.standard_normal((2, 5, 8))
    head.forward(x); head.backward(w)
    lengths, real = [head.nq, head.nv], dora._col_norm      # the query's first, as forward works them out
    for name in ("Aq", "Bq", "mq", "Av", "Bv", "mv"):
        start = getattr(head, name)

        def output(value):
            setattr(head, name, value)
            left = iter(lengths)
            dora._col_norm = lambda V: next(left)
            try:
                return float(np.sum(head.forward(x) * w))
            finally:
                dora._col_norm = real
        assert rel_error(getattr(head, "d" + name), numerical_grad(output, start.copy())) < 1e-4, name
        setattr(head, name, start)

def test_apply_lora_passes_detach_norm_to_every_head():
    for arch in ("gpt2", "llama"):
        grads = {}
        for detach in (None, False, True):
            m = _tiny_base(20, arch=arch)
            apply_lora(m, rank=2, alpha=4.0, method="dora", **({} if detach is None else {"detach_norm": detach}))
            heads = [head for block in m.blocks for head in block.attn.heads]
            for i, head in enumerate(heads):
                head.Bq, head.Bv = np.random.default_rng(i).standard_normal((2, *head.Bq.shape)) * 0.1
            x = np.random.default_rng(9).integers(0, 20, size=(4, 17))
            logits, _ = m.forward(x[:, :-1], x[:, 1:]); m.backward()
            grads[detach] = [logits] + [[getattr(head, "d" + name) for name in ("Aq", "Bq", "Av", "Bv", "mq", "mv")]
                                        for head in heads]
        assert np.array_equal(grads[False][0], grads[True][0]) and len(grads[True]) == 5
        for default, full, held in zip(grads[None][1:], grads[False][1:], grads[True][1:]):
            assert all(np.array_equal(a, b) for a, b in zip(default, full))
            assert not any(np.allclose(a, b, rtol=1e-3) for a, b in zip(full[:4], held[:4]))
            assert all(np.array_equal(a, b) for a, b in zip(full[4:], held[4:]))
    try:
        apply_lora(_tiny_base(20), detach_norm=True)
        assert False, "LoRA has no lengths to hold constant"
    except ValueError as e:
        assert "detach_norm" in str(e)

def test_dora_zero_init_is_noop():
    from forge.dora import DoRALinear
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    d = DoRALinear(W, rank=2, alpha=4.0)
    x = rng.standard_normal((3, 6)).astype(np.float64)
    assert np.allclose(d.forward(x), x @ W)

def test_dora_merged_matches_forward():
    from forge.dora import DoRALinear
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    d = DoRALinear(W, rank=2, alpha=4.0, seed=2)
    d.B = rng.standard_normal((2, 5)) * 0.1
    x = rng.standard_normal((3, 6)).astype(np.float64)
    assert np.allclose(d.forward(x), x @ d.merged_weight())


# ---------------------------------------------------------------------------
# QLoRA-style int8 quantization of the frozen base
# ---------------------------------------------------------------------------

def test_int8_roundtrip_is_close():
    from forge.quant import quantize_int8, dequantize_int8, quantization_error
    rng = np.random.default_rng(0)
    W = rng.standard_normal((64, 48)).astype(np.float32)
    assert quantization_error(W) < 0.02        # <2% reconstruction error
    q, s = quantize_int8(W)
    assert q.dtype == np.int8 and s.shape == (48,)

def test_quantized_lora_gradients_unaffected():
    # the adapters must train correctly even though the base is quantized
    from forge.quant import QuantizedLoRALinear
    rng = np.random.default_rng(0)
    IN, OUT, R = 6, 5, 2
    W = rng.standard_normal((IN, OUT)).astype(np.float64)
    ql = QuantizedLoRALinear(W, rank=R, alpha=4.0, seed=1)
    ql.A = ql.A.astype(np.float64); ql.B = rng.standard_normal((R, OUT)) * 0.1
    x = rng.standard_normal((2, 4, IN)).astype(np.float64)
    w = rng.standard_normal((2, 4, OUT))
    def fx(xx): return float(np.sum(ql.forward(xx) * w))
    ql.forward(x); dx = ql.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    A0 = ql.A.copy()
    def fA(AA):
        ql.A = AA; return float(np.sum(ql.forward(x) * w))
    ql.forward(x); ql.backward(w)
    assert rel_error(ql.dA, numerical_grad(fA, A0.copy())) < 1e-4
    ql.A = A0
    B0 = ql.B.copy()
    def fB(BB):
        ql.B = BB; return float(np.sum(ql.forward(x) * w))
    ql.forward(x); ql.backward(w)
    assert rel_error(ql.dB, numerical_grad(fB, B0.copy())) < 1e-4
    ql.B = B0
    # The same adapters on a float layer that holds the dequantized weight get
    # the same gradients: storing the frozen base as int8 changes nothing else.
    from forge.quant import dequantize_int8
    lora = LoRALinear(dequantize_int8(ql.q, ql.scale).astype(np.float64), rank=R, alpha=4.0)
    lora.A, lora.B = ql.A, ql.B
    ql.forward(x); dx_q = ql.backward(w)
    lora.forward(x); dx_f = lora.backward(w)
    assert np.allclose(dx_q, dx_f) and np.allclose(ql.dA, lora.dA) and np.allclose(ql.dB, lora.dB)

def test_quantization_saves_memory():
    from forge.quant import QuantizedLoRALinear
    ql = QuantizedLoRALinear(np.zeros((256, 256), np.float32))
    qb, fb = ql.memory_report()
    assert fb / qb > 3.5     # ~4x smaller


# ---------------------------------------------------------------------------
# Adapter save / load / hot-swap and perplexity
# ---------------------------------------------------------------------------

def test_adapter_save_load_roundtrip(tmp_path=None):
    import tempfile, os
    ds = CharDataset("the cat sat on the mat " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=2, alpha=4.0)
    # move adapters off zero
    for blk in m.blocks:
        for h in blk.attn.heads:
            h.Bq = np.random.default_rng(0).standard_normal(h.Bq.shape).astype(np.float32) * 0.1
    from forge.adapters import save_adapters, load_adapters
    x, _ = ds.get_batch(2, np.random.default_rng(1))
    adapted, _ = m.forward(x)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "ad.npz")
    save_adapters(m, p)
    before = m.blocks[0].attn.heads[0].Bq.copy()
    # zero them, then load back
    for blk in m.blocks:
        for h in blk.attn.heads:
            h.Bq = np.zeros_like(h.Bq)
    assert not np.allclose(m.forward(x)[0], adapted)
    load_adapters(m, p)
    assert np.array_equal(m.blocks[0].attn.heads[0].Bq, before)
    assert np.array_equal(m.forward(x)[0], adapted)       # the same outputs, bit for bit

def test_perplexity_lower_after_adapting():
    from forge.adapters import perplexity
    ds = CharDataset("to be or not to be that is the question " * 40, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=4, alpha=8.0)
    ppl_before = perplexity(m, ds, "to be or not to be that is the question " * 3)
    rng = np.random.default_rng(0); opt = Adam(lr=5e-3)
    for _ in range(120):
        x, y = ds.get_batch(16, rng); m.forward(x, y); m.backward()
        opt.step(lora_params_and_grads(m))
    ppl_after = perplexity(m, ds, "to be or not to be that is the question " * 3)
    assert ppl_after < ppl_before        # adaptation reduces perplexity



# ---------------------------------------------------------------------------
# DoRA integrated into the attention fine-tuning path (DoRAHead)
# ---------------------------------------------------------------------------

def test_dora_head_gradients():
    from forge.adapt import DoRAHead
    rng = np.random.default_rng(0)
    C, hd = 8, 8
    base = SelfAttentionHead(C, hd, rng)
    for a in ("Wq", "Wk", "Wv"):
        setattr(base, a, getattr(base, a).astype(np.float64))
    head = DoRAHead(base, rank=2, alpha=4.0, seed=1)
    for a in ("Aq", "Bq", "mq", "Av", "Bv", "mv"):
        setattr(head, a, getattr(head, a).astype(np.float64))
    head.Bq = rng.standard_normal(head.Bq.shape) * 0.1
    head.Bv = rng.standard_normal(head.Bv.shape) * 0.1
    x = rng.standard_normal((2, 5, C)).astype(np.float64)
    w = rng.standard_normal((2, 5, hd))
    def fx(xx): return float(np.sum(head.forward(xx) * w))
    head.forward(x); dx = head.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    for a in ("Aq", "Bq", "mq", "Av", "Bv", "mv"):
        P0 = getattr(head, a).copy()
        def fP(PP, a=a):
            setattr(head, a, PP); return float(np.sum(head.forward(x) * w))
        head.forward(x); head.backward(w)
        assert rel_error(getattr(head, "d" + a), numerical_grad(fP, P0.copy())) < 1e-4
        setattr(head, a, P0)

def test_dora_finetune_leaves_base_frozen():
    ds = CharDataset("the cat sat on the mat and the dog ran " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    rng = np.random.default_rng(0); opt = Adam(lr=3e-3)
    for _ in range(20):
        x, y = ds.get_batch(16, rng); m.forward(x, y); m.backward()
        opt.step(m.params_and_grads())
    base = snapshot_base(m)
    apply_lora(m, rank=2, alpha=4.0, method="dora")
    opt2 = Adam(lr=5e-3)
    for _ in range(30):
        x, y = ds.get_batch(16, rng); m.forward(x, y); m.backward()
        opt2.step(lora_params_and_grads(m))
    assert base_unchanged(m, base)
    assert not np.allclose(m.blocks[0].attn.heads[0].Bq, 0)

def test_dora_finetune_reduces_loss():
    ds = CharDataset("to be or not to be that is the question " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=4, alpha=8.0, method="dora")
    rng = np.random.default_rng(0); opt = Adam(lr=5e-3)
    losses = []
    for _ in range(120):
        x, y = ds.get_batch(16, rng); _, l = m.forward(x, y); m.backward()
        opt.step(lora_params_and_grads(m)); losses.append(float(l))
    assert losses[-1] < losses[0] * 0.85

def test_dora_works_on_llama_arch():
    ds = CharDataset("to be or not to be " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size, arch="llama")
    apply_lora(m, rank=2, alpha=4.0, method="dora")
    rng = np.random.default_rng(0); opt = Adam(lr=5e-3)
    losses = []
    for _ in range(80):
        x, y = ds.get_batch(16, rng); _, l = m.forward(x, y); m.backward()
        opt.step(lora_params_and_grads(m)); losses.append(float(l))
    assert np.isfinite(losses[-1]) and losses[-1] < losses[0]

def test_dora_adapter_save_load_roundtrip():
    import tempfile, os
    ds = CharDataset("the cat sat on the mat " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size)
    apply_lora(m, rank=2, alpha=4.0, method="dora")
    rng = np.random.default_rng(0)
    for blk in m.blocks:
        for h in blk.attn.heads:
            h.Bq = rng.standard_normal(h.Bq.shape).astype(np.float32) * 0.1
            h.mq = h.mq + 0.05
    from forge.adapters import save_adapters, load_adapters
    x, _ = ds.get_batch(2, np.random.default_rng(1))
    adapted, _ = m.forward(x)
    p = os.path.join(tempfile.mkdtemp(), "dora.npz")
    save_adapters(m, p)
    bq0 = m.blocks[0].attn.heads[0].Bq.copy()
    mq0 = m.blocks[0].attn.heads[0].mq.copy()
    for blk in m.blocks:
        for h in blk.attn.heads:
            h.Bq = np.zeros_like(h.Bq); h.mq = np.zeros_like(h.mq)
    load_adapters(m, p)
    assert np.array_equal(m.blocks[0].attn.heads[0].Bq, bq0)
    assert np.array_equal(m.blocks[0].attn.heads[0].mq, mq0)   # magnitude round-trips too
    assert np.array_equal(m.forward(x)[0], adapted)            # the same outputs, bit for bit


# ===========================================================================
# BACKBONE COVERAGE: gradcheck harness, attention internals, data pipeline
# ---------------------------------------------------------------------------
# The tests below exercise the frozen backbone that LoRA/DoRA sit on top of.
# They are behavior-focused: the gradient-check idiom (upcast to float64, set
# adapter B to a small nonzero value, compare analytic vs central-difference)
# is the same one the existing adapter tests use. A handful PIN current
# behavior where the production code has a genuine wart, and each is flagged with
# a "PIN:" comment and reported, per the no-fix-production-source constraint.
# ===========================================================================


# ---------------------------------------------------------------------------
# 1-2. gradcheck.py self-test: the checker itself must be trustworthy
# ---------------------------------------------------------------------------

def test_numerical_grad_matches_known_analytic():
    # f(x) = sum(x**2)  =>  df/dx = 2x, exactly. If the central-difference
    # helper can't reproduce a gradient we can compute by hand, every other
    # gradient check in this suite is meaningless.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3)).astype(np.float64)
    def f(xx): return float(np.sum(xx ** 2))
    num = numerical_grad(f, x.copy())
    assert rel_error(num, 2.0 * x) < 1e-6


def test_rel_error_bounds_and_zero_safety():
    # Identical arrays => ~0; exact opposites => ~1; all-zero inputs must NOT
    # divide by zero (the 1e-12 denom floor guards it).
    rng = np.random.default_rng(1)
    v = rng.standard_normal((5, 5)).astype(np.float64)
    assert rel_error(v, v) == 0.0
    assert abs(rel_error(v, -v) - 1.0) < 1e-12
    z = np.zeros((3, 3))
    err = rel_error(z, z)
    assert np.isfinite(err) and err == 0.0


def test_run_all_checks_passes():
    # The bundled gradient check over all five primitives (Matmul, Softmax,
    # LayerNorm, GELU, CrossEntropy) must return True.
    from forge.backbone.gradcheck import run_all_checks
    assert run_all_checks(seed=0) is True


# ---------------------------------------------------------------------------
# 3. Base (frozen) SelfAttentionHead backward: the plain head, no adapters
# ---------------------------------------------------------------------------

def test_loss_is_right_for_a_token_the_model_rules_out():
    # The score is so low that its probability is 0 in floating point. The loss is
    # still the gap between the two scores, not infinite or capped.
    for dtype in (np.float32, np.float64):
        logits = np.array([[0.0, -1000.0], [3.0, 3.0]], dtype=dtype)
        loss = CrossEntropy().forward(logits, np.array([1, 0]))
        assert abs(loss - (1000 + np.log(2)) / 2) < 1e-4, (dtype.__name__, loss)


def test_base_head_backward_gradcheck():
    rng = np.random.default_rng(0)
    C, hd = 8, 8
    head = SelfAttentionHead(C, hd, rng)
    for a in ("Wq", "Wk", "Wv"):
        setattr(head, a, getattr(head, a).astype(np.float64))
    x = rng.standard_normal((2, 5, C)).astype(np.float64)
    w = rng.standard_normal((2, 5, hd))
    def fx(xx): return float(np.sum(head.forward(xx) * w))
    head.forward(x); dx = head.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    for a in ("Wq", "Wk", "Wv"):
        P0 = getattr(head, a).copy()
        def fP(PP, a=a):
            setattr(head, a, PP); return float(np.sum(head.forward(x) * w))
        head.forward(x); head.backward(w)
        assert rel_error(getattr(head, "d" + a), numerical_grad(fP, P0.copy())) < 1e-4
        setattr(head, a, P0)


# ---------------------------------------------------------------------------
# 4-5. Causal masking and attention-weight shape guarantees
# ---------------------------------------------------------------------------

def test_causal_mask_is_lower_triangular():
    from forge.backbone.attention import causal_mask
    T = 6
    m = causal_mask(T)
    assert m.shape == (T, T) and m.dtype == bool
    # row 0 may attend only to itself; the last row may attend to all T.
    assert m[0].sum() == 1
    assert m[T - 1].sum() == T
    # strictly lower-triangular-inclusive: no True above the diagonal.
    assert not m[np.triu_indices(T, k=1)].any()


def test_attention_weights_causal_and_row_normalized():
    rng = np.random.default_rng(2)
    C, hd, T = 8, 8, 5
    head = SelfAttentionHead(C, hd, rng)
    x = rng.standard_normal((2, T, C)).astype(np.float64)
    head.forward(x)
    att = head.att                                   # (B,T,T)
    # every query row is a probability distribution over keys
    assert np.allclose(att.sum(axis=-1), 1.0)
    # future positions get ~zero weight. The mask sentinel is -1e9 (not -inf),
    # so use atol rather than exact-zero.
    iu = np.triu_indices(T, k=1)
    assert np.max(np.abs(att[:, iu[0], iu[1]])) < 1e-6


# ---------------------------------------------------------------------------
# 6. KV-cache inference path matches the masked slow path
# ---------------------------------------------------------------------------

def test_kv_cache_matches_slow_path():
    rng = np.random.default_rng(0)
    C, hd, T = 8, 8, 4
    head = SelfAttentionHead(C, hd, rng)
    for a in ("Wq", "Wk", "Wv"):
        setattr(head, a, getattr(head, a).astype(np.float64))
    x = rng.standard_normal((1, T, C)).astype(np.float64)
    slow = head.forward(x)                            # full causal attention
    # feed the SAME prefix one token at a time through the cache
    head.reset_cache()
    last = None
    for pos in range(T):
        last = head.forward_cached(x[:, pos:pos + 1, :], pos)
    # the incremental final-token output must equal the slow path's last row
    assert np.allclose(last[:, 0, :], slow[:, -1, :], atol=1e-9)


def test_kv_cache_sliding_window_cap():
    rng = np.random.default_rng(0)
    C, hd = 8, 8
    head = SelfAttentionHead(C, hd, rng)
    x = rng.standard_normal((1, 1, C)).astype(np.float64)
    head.reset_cache()
    cap = 3
    for pos in range(10):
        head.forward_cached(x, pos, max_context=cap)
    # the cache is a sliding window: it never grows past max_context
    assert head._k_cache.shape[1] == cap
    assert head._v_cache.shape[1] == cap


def test_rope_at_clamps_past_table():
    from forge.backbone.rope import RoPE
    rng = np.random.default_rng(0)
    rope = RoPE(8, max_seq=4)                         # table covers positions 0..3
    head = SelfAttentionHead(8, 8, rng, rope=rope)
    x1 = rng.standard_normal((1, 1, 8)).astype(np.float64)
    past = head._rope_at(x1, 100)                     # way past the table
    clamped = head._rope_at(x1, 3)                    # last valid index
    assert np.all(np.isfinite(past))
    assert np.allclose(past, clamped)                 # clamped, not out-of-bounds


# ---------------------------------------------------------------------------
# 7. GroupedQueryAttention: repeat-then-sum-back KV grad + config guards
# ---------------------------------------------------------------------------

def test_gqa_gradcheck():
    from forge.backbone.attention import GroupedQueryAttention
    rng = np.random.default_rng(1)
    d_model, n_heads, n_kv = 8, 4, 2
    gqa = GroupedQueryAttention(d_model, n_heads, n_kv, rng)
    for a in ("Wq", "Wk", "Wv", "Wo"):
        setattr(gqa, a, getattr(gqa, a).astype(np.float64))
    x = rng.standard_normal((2, 5, d_model)).astype(np.float64)
    w = rng.standard_normal((2, 5, d_model))
    def fx(xx): return float(np.sum(gqa.forward(xx) * w))
    gqa.forward(x); dx = gqa.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    # Wk/Wv carry the repeat-then-sum-back KV gradient (each KV head is shared
    # by a group of query heads); Wq/Wo are ordinary. Check all four.
    for a in ("Wq", "Wk", "Wv", "Wo"):
        P0 = getattr(gqa, a).copy()
        def fP(PP, a=a):
            setattr(gqa, a, PP); return float(np.sum(gqa.forward(x) * w))
        gqa.forward(x); gqa.backward(w)
        assert rel_error(getattr(gqa, "d" + a), numerical_grad(fP, P0.copy())) < 1e-4
        setattr(gqa, a, P0)


def test_gqa_kv_cache_saving_ratio():
    from forge.backbone.attention import GroupedQueryAttention
    rng = np.random.default_rng(0)
    gqa = GroupedQueryAttention(8, 4, 2, rng)
    # 4 query heads sharing 2 KV heads => the KV-cache is 2x smaller
    assert gqa.kv_cache_saving() == 2.0
    mqa = GroupedQueryAttention(8, 4, 1, rng)         # multi-query extreme
    assert mqa.kv_cache_saving() == 4.0


def test_gqa_bad_config_raises():
    from forge.backbone.attention import GroupedQueryAttention
    rng = np.random.default_rng(0)
    # n_heads must be a multiple of n_kv_heads (4 % 3 != 0). d_model=8 is
    # divisible by n_heads=4, so the *n_kv_heads* assert is the one that fires.
    try:
        GroupedQueryAttention(8, 4, 3, rng)
        assert False, "expected AssertionError for n_heads % n_kv_heads != 0"
    except AssertionError as e:
        assert "multiple" in str(e)


# ---------------------------------------------------------------------------
# 8-9. CharDataset: batch window math and tokenization edge cases
# ---------------------------------------------------------------------------

def test_get_batch_shapes_and_shift():
    ds = CharDataset("the cat sat on the mat " * 20, block_size=8)
    rng = np.random.default_rng(0)
    batch = 5
    x, y = ds.get_batch(batch, rng)
    assert x.shape == (batch, ds.block_size)
    assert y.shape == (batch, ds.block_size)
    # target is the input shifted by one: y[b, j] == x[b, j+1] for all j.
    assert np.array_equal(y[:, :-1], x[:, 1:])


def test_get_batch_empty_range_raises():
    # A corpus of length exactly block_size+1 makes the sampling range empty
    # (n = len - block - 1 == 0). get_batch now raises a CLEAR ValueError naming
    # the block size, instead of letting rng.integers(0, 0) surface a raw
    # "high <= 0".
    ds = CharDataset("abcde", block_size=4)           # len 5 == block_size + 1
    assert len(ds.data) == ds.block_size + 1
    try:
        ds.get_batch(2, np.random.default_rng(0))
        assert False, "expected ValueError on empty sampling range"
    except ValueError as e:
        assert "corpus too short" in str(e) and "block_size=4" in str(e)


def test_chardataset_empty_text():
    ds = CharDataset("", block_size=4)
    assert ds.vocab_size == 0
    assert ds.stoi == {} and ds.itos == {}
    assert ds.data.shape == (0,)


def test_chardataset_encode_unseen_raises():
    ds = CharDataset("abc", block_size=2)
    try:
        ds.encode("z")                                # 'z' not in the vocab
        assert False, "expected KeyError for an unseen character"
    except KeyError:
        pass


def test_chardataset_decode_encode_roundtrip():
    ds = CharDataset("the quick brown fox", block_size=4)
    s = "brown fox"
    assert ds.decode(ds.encode(s)) == s


# ---------------------------------------------------------------------------
# 10-11. adapters.py save/load error paths and perplexity guards
# ---------------------------------------------------------------------------

def _adapted_base(seed=0, rank=2, method="lora"):
    ds = CharDataset("the cat sat on the mat " * 30, block_size=16)
    m = _tiny_base(ds.vocab_size, seed=seed)
    apply_lora(m, rank=rank, alpha=4.0, method=method)
    return ds, m


def test_load_adapters_missing_key_raises():
    from forge.adapters import load_adapters
    import tempfile, os
    _, m = _adapted_base()
    p = os.path.join(tempfile.mkdtemp(), "bad.npz")
    # a .npz that lacks every expected adapter key
    np.savez(p, __meta__=np.array([2, 2], dtype=np.int64), junk=np.zeros(3))
    try:
        load_adapters(m, p)
        assert False, "expected KeyError for a missing adapter key"
    except KeyError as e:
        assert "missing" in str(e)


def test_load_adapters_shape_mismatch_raises():
    from forge.adapters import save_adapters, load_adapters
    import tempfile, os
    ds = CharDataset("the cat sat on the mat " * 30, block_size=16)
    m2 = _tiny_base(ds.vocab_size); apply_lora(m2, rank=2, alpha=4.0)
    p = os.path.join(tempfile.mkdtemp(), "r2.npz")
    save_adapters(m2, p)
    # a model with a DIFFERENT rank has incompatible adapter shapes
    m4 = _tiny_base(ds.vocab_size); apply_lora(m4, rank=4, alpha=4.0)
    try:
        load_adapters(m4, p)
        assert False, "expected ValueError for a shape mismatch"
    except ValueError as e:
        assert "shape" in str(e)


def test_load_adapters_npz_suffix_append_branch():
    from forge.adapters import save_adapters, load_adapters
    import tempfile, os
    _, m = _adapted_base()
    rng = np.random.default_rng(0)
    for blk in m.blocks:
        for h in blk.attn.heads:
            h.Bq = rng.standard_normal(h.Bq.shape).astype(np.float32) * 0.1
    noext = os.path.join(tempfile.mkdtemp(), "ad")    # NO .npz suffix
    save_adapters(m, noext)                           # np.savez appends .npz
    assert os.path.exists(noext + ".npz")
    before = m.blocks[0].attn.heads[0].Bq.copy()
    for blk in m.blocks:
        for h in blk.attn.heads:
            h.Bq = np.zeros_like(h.Bq)
    # loading with the suffix-less path exercises the ".npz"-append branch
    loaded = load_adapters(m, noext)
    assert loaded > 0
    assert np.allclose(m.blocks[0].attn.heads[0].Bq, before)


def _adapters(m):
    """A copy of every adapter array in the model, by name."""
    from forge.adapters import _iter_head_adapters
    return {name: getattr(owner, attr).copy() for name, owner, attr in _iter_head_adapters(m)}


def _refused(m, path, message):
    """load_adapters(m, path) fails with that message and leaves the model as it was."""
    from forge.adapters import load_adapters
    before = _adapters(m)
    try:
        load_adapters(m, path)
    except (KeyError, ValueError) as e:
        after = _adapters(m)
        assert message in str(e), e
        assert before.keys() == after.keys() and all(np.array_equal(before[k], after[k]) for k in before)
        return True
    return False


def test_an_adapter_file_loads_whole_or_not_at_all():
    from forge.adapters import save_adapters, load_adapters
    import tempfile
    _, m = _adapted_base()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "adapters.npz")
        good = {name: array + 1 for name, array in _adapters(m).items()}
        last = list(good)[-1]
        for what, arrays, message in (
                ("one missing", {k: v for k, v in good.items() if k != last}, f"missing {last}"),
                ("one of another shape", {**good, last: good[last][:-1]}, f"{last}: shape"),
                ("one that isn't numbers", {**good, last: np.full(good[last].shape, "x")}, "could not convert"),
                ("one too many", {**good, "L2_H0_Aq": good[last]}, "L2_H0_Aq")):
            np.savez(path, **arrays)
            assert _refused(m, path, message), what
        _, dora = _adapted_base(method="dora")
        save_adapters(dora, path)
        assert _refused(m, path, "L0_H0_mq"), "a DoRA file on a LoRA model"
        four, eight = (apply_lora(GPT(vocab_size=11, d_model=32, n_heads=heads, n_kv_heads=heads // 2, n_layers=2,
                                      block_size=8, seed=0), rank=2, alpha=4.0) for heads in (4, 8))
        assert {k: v.shape for k, v in _adapters(four).items()} == {k: v.shape for k, v in _adapters(eight).items()}
        save_adapters(four, path)
        assert _refused(eight, path, "[2 4] layers and heads, and this model has [2 8]")
        assert load_adapters(four, path) == 8


def test_an_adapter_file_for_another_alpha_is_refused():
    from forge.adapters import save_adapters, load_adapters
    import tempfile
    _, m = _adapted_base()                          # alpha=4.0
    other = _tiny_base(_adapted_base()[0].vocab_size)
    apply_lora(other, rank=2, alpha=8.0)            # would apply the update at twice the strength
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "adapters.npz")
        save_adapters(m, path)
        assert _refused(other, path, "alpha=4.0, and this model has alpha=8.0")
        assert load_adapters(m, path) == 16
        try:
            load_adapters(_tiny_base(11), path)
            assert False, "expected ValueError for a model without adapters"
        except ValueError as e:
            assert "apply_lora first" in str(e)
        for damaged in ([], [4.0, 4.0], "4.0"):
            np.savez(path, __alpha__=damaged, **_adapters(m))
            assert _refused(m, path, "alpha"), damaged
        # files from before alpha was saved can't be checked for it
        np.savez(path, __meta__=np.array([2, 2], dtype=np.int64), **_adapters(m))
        assert load_adapters(other, path) == 16


def test_random_adapters_come_back_bit_for_bit():
    from forge.adapters import save_adapters, load_adapters, _iter_head_adapters
    import tempfile
    rng = np.random.default_rng(26)
    odd = np.array([0.0, -0.0, 1e-45, 3.4e38, np.inf, np.nan], dtype=np.float32)

    def model(width, layers, heads, kv_heads, rank, alpha, method):
        m = GPT(vocab_size=7, d_model=width, n_heads=heads, n_layers=layers, block_size=6,
                seed=0, n_kv_heads=kv_heads)
        return apply_lora(m, rank=rank, alpha=alpha, method=method)

    with tempfile.TemporaryDirectory() as d:
        for case in range(40):
            layers, heads, rank = (int(n) for n in rng.integers(1, 4, size=3))
            method = ("lora", "dora", "gqa")[case % 3]
            config = dict(width=16 * heads, layers=layers, heads=2 * heads, rank=rank, alpha=float(rng.integers(1, 33)) / 2,
                          kv_heads=heads if method == "gqa" else None, method="dora" if method == "dora" else "lora")
            m, fresh = model(**config), model(**config)
            for _, owner, attr in _iter_head_adapters(m):
                array = rng.standard_normal(getattr(owner, attr).shape).astype(np.float32)
                array.flat[rng.integers(array.size)] = rng.choice(odd)
                setattr(owner, attr, array)
            path = save_adapters(m, os.path.join(d, f"{case}.npz"))
            load_adapters(fresh, path)
            saved, loaded = _adapters(m), _adapters(fresh)
            assert saved.keys() == loaded.keys() and all(
                saved[k].tobytes() == loaded[k].tobytes() and loaded[k].dtype == np.float32 for k in saved), config
            for changed in ({"layers": layers + 1}, {"rank": rank + 1}, {"alpha": config["alpha"] + 1},
                            {"width": 32 * heads}, {"heads": 4 * heads, "kv_heads": config["kv_heads"] and 2 * heads},
                            {"method": "lora" if method == "dora" else "dora", "kv_heads": None}):
                assert _refused(model(**{**config, **changed}), path, ""), (config, changed)


class _MakesAFolder:
    """Unpickling one of these runs os.mkdir(path)."""
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_load_adapters_refuses_pickled_data():
    from forge.adapters import save_adapters, load_adapters
    import tempfile
    d = tempfile.mkdtemp()
    ran = os.path.join(d, "the pickle ran")
    _, m = _adapted_base()
    good, in_an_array, bare = (os.path.join(d, name) for name in ("good.npz", "array.npz", "bare.npz"))
    save_adapters(m, good)
    arrays = dict(np.load(good))
    arrays["L0_H0_Aq"] = np.array([_MakesAFolder(ran)], dtype=object)
    np.savez(in_an_array, **arrays)
    with open(bare, "wb") as f:
        pickle.dump(_MakesAFolder(ran), f)
    for path in (in_an_array, bare):
        try:
            load_adapters(m, path)
            assert False, f"expected ValueError for {os.path.basename(path)}"
        except ValueError as e:
            assert "pickle" in str(e)
        assert not os.path.exists(ran)
    # the file is a real trap: allowing pickles would have run it
    np.load(in_an_array, allow_pickle=True)["L0_H0_Aq"]
    assert os.path.exists(ran)


def test_save_adapters_guard_when_no_adapters():
    from forge.adapters import save_adapters
    import tempfile, os
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    # an adapter-free model: empty the blocks so the adapter iterator yields
    # nothing and the explicit guard fires (rather than an AttributeError).
    m.blocks = []
    p = os.path.join(tempfile.mkdtemp(), "empty.npz")
    try:
        save_adapters(m, p)
        assert False, "expected ValueError when there are no adapters"
    except ValueError as e:
        assert "apply_lora" in str(e)


def test_save_adapters_unadapted_model_raises_valueerror():
    # On a NORMAL, un-adapted GPT, save_adapters must hit its friendly
    # "call apply_lora first" guard, NOT an opaque AttributeError from reading
    # Aq/Bq on a plain SelfAttentionHead. The guard checks the `_lora` flag that
    # apply_lora sets, so it fires before any adapter attribute is touched.
    from forge.adapters import save_adapters
    import tempfile, os
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)                     # never adapted
    p = os.path.join(tempfile.mkdtemp(), "x.npz")
    try:
        save_adapters(m, p)
        assert False, "expected an error saving an un-adapted model"
    except ValueError as e:
        assert "apply_lora" in str(e)                 # the clear guard, not AttributeError


def test_perplexity_short_text_guard():
    from forge.adapters import perplexity
    _, m = _adapted_base()
    ds = CharDataset("the cat sat on the mat " * 30, block_size=16)
    # text shorter than block_size + 1 tokens must raise, not silently divide
    try:
        perplexity(m, ds, "the")
        assert False, "expected ValueError for too-short text"
    except ValueError as e:
        assert "short" in str(e)


def test_perplexity_stride_not_block_branch():
    from forge.adapters import perplexity
    _, m = _adapted_base()
    ds = CharDataset("the cat sat on the mat " * 30, block_size=16)
    text = "the cat sat on the mat " * 6
    # stride < block => overlapping windows; each window is weighted by `block`
    ppl = perplexity(m, ds, text, block_size=8, stride=4)
    assert np.isfinite(ppl) and ppl > 0.0


# ---------------------------------------------------------------------------
# 12. apply_lora dispatch: bad method + the MHA-only limitation
# ---------------------------------------------------------------------------

def test_apply_lora_bogus_method_raises():
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _tiny_base(ds.vocab_size)
    try:
        apply_lora(m, rank=2, alpha=4.0, method="bogus")
        assert False, "expected ValueError for an unknown adapter method"
    except ValueError as e:
        assert "lora" in str(e) and "dora" in str(e)


def _gqa_base(vocab, seed=0, n_heads=4, n_kv_heads=2):
    # a GQA backbone: llama arch (RoPE/RMSNorm/SwiGLU) with fewer KV heads than
    # query heads, so blk.attn is a GroupedQueryAttention rather than MHA.
    return GPT(vocab_size=vocab, d_model=32, n_heads=n_heads, n_layers=2,
               block_size=16, seed=seed, arch="llama", n_kv_heads=n_kv_heads)


def test_apply_lora_gqa_swaps_attention():
    # apply_lora now SUPPORTS a GQA backbone: it replaces each
    # GroupedQueryAttention layer with a LoRAGroupedQueryAttention that shares
    # the frozen Q/K/V/O and adds Q,V adapters.
    from forge.backbone.attention import GroupedQueryAttention
    from forge.adapt import LoRAGroupedQueryAttention
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _gqa_base(ds.vocab_size)
    assert isinstance(m.blocks[0].attn, GroupedQueryAttention)
    apply_lora(m, rank=2, alpha=4.0)
    assert all(isinstance(blk.attn, LoRAGroupedQueryAttention) for blk in m.blocks)
    # the LoRA layer shares the base's frozen weights and zero-inits B (no-op).
    for blk in m.blocks:
        assert np.allclose(blk.attn.Bq, 0) and np.allclose(blk.attn.Bv, 0)


def test_gqa_lora_head_gradients():
    # GRADIENT-CHECK the GQA LoRA adapter grads in float64 with nonzero B, the
    # same idiom as test_lora_head_gradients. No RoPE here (matches the base
    # test_gqa_gradcheck): the adapter math is independent of RoPE, whose own
    # backward is already gradient-checked.
    from forge.backbone.attention import GroupedQueryAttention
    from forge.adapt import LoRAGroupedQueryAttention
    rng = np.random.default_rng(1)
    d_model, n_heads, n_kv = 8, 4, 2
    base = GroupedQueryAttention(d_model, n_heads, n_kv, rng)
    for a in ("Wq", "Wk", "Wv", "Wo"):
        setattr(base, a, getattr(base, a).astype(np.float64))
    head = LoRAGroupedQueryAttention(base, rank=2, alpha=4.0, seed=1)
    for a in ("Aq", "Bq", "Av", "Bv"):
        setattr(head, a, getattr(head, a).astype(np.float64))
    head.Bq = rng.standard_normal(head.Bq.shape) * 0.1        # nonzero B
    head.Bv = rng.standard_normal(head.Bv.shape) * 0.1
    x = rng.standard_normal((2, 5, d_model)).astype(np.float64)
    w = rng.standard_normal((2, 5, d_model))                  # output is (B,T,d_model)
    def fx(xx): return float(np.sum(head.forward(xx) * w))
    head.forward(x); dx = head.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    for a in ("Aq", "Bq", "Av", "Bv"):
        P0 = getattr(head, a).copy()
        def fP(PP, a=a):
            setattr(head, a, PP); return float(np.sum(head.forward(x) * w))
        head.forward(x); head.backward(w)
        assert rel_error(getattr(head, "d" + a), numerical_grad(fP, P0.copy())) < 1e-4
        setattr(head, a, P0)


def test_gqa_lora_finetune_leaves_base_frozen():
    # The frozen/trainable split must hold on a GQA backbone too: after a real
    # fine-tune, the base Q/K/V/O and embeddings are byte-identical while the
    # adapters have moved.
    #
    # np.errstate: numpy 2.0.x on darwin emits SPURIOUS "divide by zero /
    # overflow / invalid encountered in matmul" RuntimeWarnings from the SIMD
    # float32 matmul kernel in the base GroupedQueryAttention path (a matmul has
    # no division, so "divide by zero" is provably not a real event: it is a
    # leaked FPE status flag). The base GQA model reproduces it with NO LoRA
    # involved. We suppress that platform noise here, but the explicit isfinite
    # assertions below still turn any GENUINE divergence into a hard failure, so
    # nothing real is hidden.
    ds = CharDataset("the cat sat on the mat and the dog ran " * 20, block_size=16)
    m = _gqa_base(ds.vocab_size)
    losses = []
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        # pretrain the FULL model briefly so the base demonstrably CAN move...
        rng = np.random.default_rng(0); opt = Adam(lr=3e-3)
        for _ in range(20):
            x, y = ds.get_batch(16, rng); _, l = m.forward(x, y); m.backward()
            opt.step(m.params_and_grads()); losses.append(float(l))
        base = snapshot_base(m)
        # ...then LoRA-adapt and train ONLY the adapters.
        apply_lora(m, rank=2, alpha=4.0)
        opt2 = Adam(lr=5e-3)
        for _ in range(30):
            x, y = ds.get_batch(16, rng); _, l = m.forward(x, y); m.backward()
            opt2.step(lora_params_and_grads(m)); losses.append(float(l))   # only adapters
    # training stayed numerically healthy (guards against the suppression above
    # ever masking a real blow-up)
    assert np.isfinite(losses[-1])
    assert np.all(np.isfinite(m.blocks[0].attn.Bq))
    assert np.all(np.isfinite(m.blocks[0].attn.Av))
    # every base weight is byte-identical; only the adapters moved
    assert base_unchanged(m, base)
    assert not np.allclose(m.blocks[0].attn.Bq, 0)   # adapters moved off zero


def test_gqa_lora_param_count_is_small_fraction():
    # count_params must report the adapters as a small fraction of a GQA base.
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _gqa_base(ds.vocab_size)
    apply_lora(m, rank=2, alpha=4.0)
    trainable, total = count_params(m)
    assert 0 < trainable < total
    assert trainable == sum(blk.attn.n_trainable() for blk in m.blocks)
    assert trainable / total < 0.1                   # a genuinely small adapter


def test_apply_lora_dora_on_gqa_is_not_implemented():
    # LoRA is implemented for GQA; DoRA is not. apply_lora must refuse the DoRA
    # method on a GQA backbone with a clear NotImplementedError rather than
    # silently installing LoRA (which would violate the requested method) or
    # crashing opaquely.
    ds = CharDataset("the cat sat " * 20, block_size=16)
    m = _gqa_base(ds.vocab_size)
    try:
        apply_lora(m, rank=2, alpha=4.0, method="dora")
        assert False, "expected NotImplementedError for DoRA on a GQA backbone"
    except NotImplementedError as e:
        assert "DoRA" in str(e) and "GroupedQueryAttention" in str(e)


# ---------------------------------------------------------------------------
# 13. LoRALinear scaling / rank edge cases + 2-D input gradient check
# ---------------------------------------------------------------------------

def test_lora_rank1_nonunit_scaling_merged_matches_forward():
    # rank=1 with alpha != rank => scaling != 1. The merged weight must still
    # reproduce forward exactly, proving the alpha/r factor lands in both paths.
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    lora = LoRALinear(W, rank=1, alpha=3.0, seed=2)   # scaling = 3.0
    assert lora.scaling == 3.0
    lora.A = lora.A.astype(np.float64)
    lora.B = rng.standard_normal((1, 5)) * 0.1
    x = rng.standard_normal((3, 6)).astype(np.float64)
    fwd = lora.forward(x)
    assert np.allclose(fwd, x @ lora.merged_weight())
    # and the update really is scaled by alpha/r (not absorbed elsewhere)
    manual = x @ W + (x @ lora.A @ lora.B) * lora.scaling
    assert np.allclose(fwd, manual)


def test_lora_2d_input_gradcheck():
    # the existing LoRA grad tests use a 3-D (B,T,in) input; this pins the
    # leading-dim flattening for a plain 2-D (N,in) matrix.
    rng = np.random.default_rng(2)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    lora = LoRALinear(W, rank=1, alpha=3.0, seed=2)
    lora.A = lora.A.astype(np.float64)
    lora.B = rng.standard_normal((1, 5)) * 0.1
    x = rng.standard_normal((4, 6)).astype(np.float64)     # (N, in)
    w = rng.standard_normal((4, 5))
    def fx(xx): return float(np.sum(lora.forward(xx) * w))
    lora.forward(x); dx = lora.backward(w)
    assert rel_error(dx, numerical_grad(fx, x.copy())) < 1e-4
    A0 = lora.A.copy(); B0 = lora.B.copy()
    def fA(AA): lora.A = AA; return float(np.sum(lora.forward(x) * w))
    lora.forward(x); lora.backward(w)
    assert rel_error(lora.dA, numerical_grad(fA, A0.copy())) < 1e-4
    lora.A = A0
    def fB(BB): lora.B = BB; return float(np.sum(lora.forward(x) * w))
    lora.forward(x); lora.backward(w)
    assert rel_error(lora.dB, numerical_grad(fB, B0.copy())) < 1e-4


# ---------------------------------------------------------------------------
# 14. DoRA numerical stability and merge equivalence
# ---------------------------------------------------------------------------

def test_dora_tiny_column_norm_stays_finite():
    # A near-zero weight column drives ||V||_col toward the 1e-8 eps floor.
    # dora_compose/dora_grads must stay finite (no 0/0), which is exactly what
    # the eps inside _col_norm buys us.
    from forge.dora import dora_compose, dora_grads
    rng = np.random.default_rng(3)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    W[:, 0] = 1e-13                                    # essentially a zero column
    A = rng.standard_normal((6, 2)) * 0.01
    B = np.zeros((2, 5))
    m = np.sqrt(np.sum(W * W, axis=0) + 1e-8)          # init magnitude = col norm
    Wp, V, n = dora_compose(W, A, B, m, scaling=2.0)
    assert np.all(np.isfinite(Wp)) and np.all(n > 0)
    dWp = rng.standard_normal((6, 5))
    dA, dB, dm = dora_grads(dWp, V, n, m, A, B, scaling=2.0)
    assert np.all(np.isfinite(dA))
    assert np.all(np.isfinite(dB))
    assert np.all(np.isfinite(dm))


def test_dora_merged_matches_forward_nondefault():
    # non-default rank AND alpha (=> non-default scaling): the folded weight
    # must still equal the forward pass.
    from forge.dora import DoRALinear
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5)).astype(np.float64)
    d = DoRALinear(W, rank=3, alpha=5.0, seed=1)       # scaling = 5/3
    assert abs(d.scaling - 5.0 / 3.0) < 1e-12
    d.B = rng.standard_normal((3, 5)) * 0.1
    d.m = d.m.astype(np.float64) + 0.03                # move magnitude off init
    x = rng.standard_normal((4, 6)).astype(np.float64)
    assert np.allclose(d.forward(x), x @ d.merged_weight())


# ---------------------------------------------------------------------------
# 15. SMOKE: entrypoint glue imports and cheapest pure helpers run
# ---------------------------------------------------------------------------

def test_smoke_entrypoints_import_and_run():
    # Import the three CLI/web entrypoints (glue only: never call serve() or a
    # full training main()) and run their cheapest pure helper for one step.
    import forge.demo as demo
    import forge.web as web            # noqa: F401  (import-only: don't serve)
    import forge.compare_dora as compare_dora

    # compare_dora._fit: one Adam step on a tiny LoRA adapter fitting x->target
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((6, 4)) / np.sqrt(6)).astype(np.float32)
    x = rng.standard_normal((8, 6)).astype(np.float32)
    target = rng.standard_normal((8, 4)).astype(np.float32)
    lora = LoRALinear(W, rank=2, alpha=4.0, seed=1)
    hist = compare_dora._fit(lora, x, target, steps=1, lr=1e-2)
    assert len(hist) == 1 and np.isfinite(hist[0])

    # demo._train_on: one training step on a tiny GPT (glue path, not main())
    ds = CharDataset("the cat sat on the mat " * 5, block_size=8)
    m = GPT(vocab_size=ds.vocab_size, d_model=16, n_heads=2, n_layers=1,
            block_size=8, seed=0)
    hist2 = demo._train_on(m, ds, "the cat sat on the mat " * 5, steps=1, lr=1e-3)
    assert len(hist2) == 1 and np.isfinite(hist2[0])


# ---------------------------------------------------------------------------
# 16. Adapter save / load on a grouped-query attention backbone
# ---------------------------------------------------------------------------

def test_gqa_adapter_save_load_restores_outputs():
    # apply_lora adapts GQA backbones, so save/load must handle them too. A GQA
    # layer carries one set of layer-level adapters and has no .heads list.
    # Swapping a saved adapter back in must reproduce the adapted outputs
    # exactly, and the adapter's size must be its trainable count in float32.
    import tempfile
    from forge.adapters import save_adapters, load_adapters, adapter_nbytes
    ds = CharDataset("to be or not to be " * 30, block_size=16)
    m = _gqa_base(ds.vocab_size)
    apply_lora(m, rank=2, alpha=4.0)
    rng = np.random.default_rng(0)
    for blk in m.blocks:
        blk.attn.Bq = (rng.standard_normal(blk.attn.Bq.shape) * 0.1).astype(np.float32)
        blk.attn.Bv = (rng.standard_normal(blk.attn.Bv.shape) * 0.1).astype(np.float32)
    x, _ = ds.get_batch(2, rng)
    adapted, _ = m.forward(x)
    trainable, _ = count_params(m)
    assert adapter_nbytes(m) == 4 * trainable
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "gqa.npz")
        save_adapters(m, p)
        for blk in m.blocks:
            blk.attn.Bq = np.zeros_like(blk.attn.Bq)
            blk.attn.Bv = np.zeros_like(blk.attn.Bv)
        assert not np.allclose(m.forward(x)[0], adapted)
        assert load_adapters(m, p) == 4 * len(m.blocks)
    assert np.array_equal(m.forward(x)[0], adapted)


# ---------------------------------------------------------------------------
# 17. A fresh adapter is a no-op on the whole model, not just one layer
# ---------------------------------------------------------------------------

def test_fresh_adapters_leave_model_logits_unchanged():
    # B starts at zero, so attaching adapters must not move a single logit.
    # LoRA adds an exact zero, so the logits are bit-identical. DoRA rebuilds
    # each weight as m * W / ||W|| with m = ||W||, the same weight up to
    # float32 rounding. Covers both architectures and a GQA backbone.
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 11, size=(2, 8))
    for arch, method, n_kv in (("gpt2", "lora", None), ("llama", "lora", None),
                               ("gpt2", "dora", None), ("llama", "dora", None),
                               ("llama", "lora", 2)):
        m = GPT(vocab_size=11, d_model=16, n_heads=4, n_layers=2, block_size=8,
                seed=0, arch=arch, n_kv_heads=n_kv)
        before, _ = m.forward(idx)
        apply_lora(m, rank=2, alpha=4.0, method=method)
        after, _ = m.forward(idx)
        if method == "lora":
            assert np.array_equal(after, before), (arch, method, n_kv)
        else:
            assert np.allclose(after, before, rtol=1e-5, atol=1e-6), (arch, method)


def test_zeroing_adapters_recovers_base_output():
    # The dashboard's "base" column zeroes the trained adapters in place
    # instead of keeping a second model. That must give back the pre-adapter
    # outputs (for DoRA the trained magnitude has to be reset as well), and
    # restoring must bring the adapted outputs back exactly.
    from forge.web import _zero_adapters, _restore_adapters
    ds = CharDataset("the cat sat on the mat and the dog ran " * 20, block_size=16)
    x, _ = ds.get_batch(2, np.random.default_rng(1))
    for method in ("lora", "dora"):
        m = _tiny_base(ds.vocab_size)
        base_logits, _ = m.forward(x)
        apply_lora(m, rank=2, alpha=4.0, method=method)
        rng = np.random.default_rng(0); opt = Adam(lr=5e-3)
        for _ in range(10):
            xb, yb = ds.get_batch(8, rng); m.forward(xb, yb); m.backward()
            opt.step(lora_params_and_grads(m))
        adapted, _ = m.forward(x)
        assert not np.allclose(adapted, base_logits, rtol=1e-5, atol=1e-6), method
        saved = _zero_adapters(m)
        zeroed, _ = m.forward(x)
        assert np.allclose(zeroed, base_logits, rtol=1e-5, atol=1e-6), method
        _restore_adapters(m, saved)
        assert np.array_equal(m.forward(x)[0], adapted), method


# ---------------------------------------------------------------------------
# 18. Merging the attention adapter back into the base weights
# ---------------------------------------------------------------------------

def test_merged_adapter_head_matches_unmerged():
    # Folding an adapter into Wq and Wv gives a plain attention head that
    # costs nothing extra at inference, and it must compute the same output
    # as the frozen head plus its adapter. The merged weights are built here
    # from the papers' formulas, not from forge's helpers:
    #   LoRA  W' = W + s*A@B
    #   DoRA  W' = m * V / ||V||_col  with  V = W + s*A@B
    # RoPE rotates q after the projection, so merging stays exact with it on.
    from forge.adapt import DoRAHead
    from forge.backbone.rope import RoPE
    rng = np.random.default_rng(0)
    C, hd, T = 8, 8, 5
    x = rng.standard_normal((2, T, C))
    for rope in (None, RoPE(hd, max_seq=T)):
        base = SelfAttentionHead(C, hd, rng, rope=rope)
        for a in ("Wq", "Wk", "Wv"):
            setattr(base, a, getattr(base, a).astype(np.float64))
        for Head in (LoRAHead, DoRAHead):
            head = Head(base, rank=2, alpha=4.0, seed=1)
            head.Aq = head.Aq.astype(np.float64); head.Av = head.Av.astype(np.float64)
            head.Bq = rng.standard_normal(head.Bq.shape) * 0.3
            head.Bv = rng.standard_normal(head.Bv.shape) * 0.3
            Vq = base.Wq + head.scaling * head.Aq @ head.Bq
            Vv = base.Wv + head.scaling * head.Av @ head.Bv
            if Head is DoRAHead:
                head.mq = head.mq * rng.uniform(0.5, 1.5, hd)
                head.mv = head.mv * rng.uniform(0.5, 1.5, hd)
                Vq = head.mq * Vq / np.linalg.norm(Vq, axis=0)
                Vv = head.mv * Vv / np.linalg.norm(Vv, axis=0)
            merged = SelfAttentionHead(C, hd, rng, rope=rope)
            merged.Wq, merged.Wk, merged.Wv = Vq, base.Wk, Vv
            assert np.allclose(head.forward(x), merged.forward(x), rtol=1e-6, atol=1e-9), \
                (Head.__name__, rope is not None)


# ---------------------------------------------------------------------------
# 19. DoRA's magnitude really is each column's length
# ---------------------------------------------------------------------------

def test_dora_magnitude_times_direction_rebuilds_weight():
    # DoRA splits a weight into a length per column (m) and a direction with
    # unit-length columns. At init, m is the base's column norms, the
    # direction is W / m, and m times the direction rebuilds W. After
    # training moves A, B and m, every column of the merged weight must still
    # have length exactly m_j and point along V = W + s*A@B.
    from forge.dora import DoRALinear
    rng = np.random.default_rng(0)
    W = rng.standard_normal((6, 5))
    d = DoRALinear(W, rank=2, alpha=4.0, seed=1)
    direction = W / d.m
    assert np.allclose(np.linalg.norm(direction, axis=0), 1.0, atol=1e-6)
    assert np.allclose(d.merged_weight(), W, atol=1e-6)
    d.A = d.A.astype(np.float64)
    d.B = rng.standard_normal((2, 5)) * 0.5
    d.m = d.m.astype(np.float64) * rng.uniform(0.5, 2.0, 5)
    Wp = d.merged_weight()
    assert np.allclose(np.linalg.norm(Wp, axis=0), d.m, rtol=1e-6)
    V = W + d.scaling * d.A @ d.B
    assert np.allclose(Wp / d.m, V / np.linalg.norm(V, axis=0), atol=1e-6)


# ---------------------------------------------------------------------------
# 20. int8 round-trip error has a hard bound, not just a typical size
# ---------------------------------------------------------------------------

def test_int8_error_within_half_a_step():
    # Each column is mapped onto 255 evenly spaced levels, scale_j apart, with
    # scale_j = max|W[:, j]| / 127. Rounding to the nearest level is off by at
    # most half a step, so every weight must satisfy
    #     |W - W_hat| <= scale_j / 2      (plus one float32 ulp of W).
    # That holds per column even beside a 50x larger column and with an
    # outlier inside a column; an all-zero column comes back exactly; each
    # column's largest weight lands on +-127. On Gaussian weights the overall
    # relative error is under 1% (about 0.6%).
    from forge.quant import quantize_int8, dequantize_int8, quantization_error
    rng = np.random.default_rng(0)
    W = rng.standard_normal((64, 48)).astype(np.float32)
    assert quantization_error(W) < 0.01
    W[:, 3] *= 50.0
    W[5, 7] = 40.0
    W[:, 9] = 0.0
    q, scale = quantize_int8(W)
    W_hat = dequantize_int8(q, scale)
    assert np.all(np.abs(W - W_hat) <= scale / 2 + np.spacing(np.abs(W)))
    assert np.array_equal(W_hat[:, 9], W[:, 9])
    nonzero = np.arange(W.shape[1]) != 9
    assert np.all(np.abs(q.astype(np.int32)).max(axis=0)[nonzero] == 127)


# ---------------------------------------------------------------------------
# 21. QLoRA adapters can absorb part of the quantization error
# ---------------------------------------------------------------------------

def test_qlora_adapters_reduce_quantization_error():
    # The adapters train on top of the int8 base, so they can learn part of
    # the rounding error. Fit a rank-4 adapter to the FLOAT base's outputs:
    # step 0 is exactly the quantized base (B = 0), and training must cut
    # that error by at least 30% (it measures about 48% at this seed).
    from forge.quant import QuantizedLoRALinear, dequantize_int8
    from forge.compare_dora import _fit
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((32, 24)) / np.sqrt(32)).astype(np.float32)
    x = rng.standard_normal((256, 32)).astype(np.float32)
    ql = QuantizedLoRALinear(W, rank=4, alpha=8.0, seed=1)
    start = float(np.mean((x @ dequantize_int8(ql.q, ql.scale) - x @ W) ** 2))
    assert start > 0
    hist = _fit(ql, x, x @ W, steps=300, lr=1e-2)
    assert np.isclose(hist[0], start, rtol=1e-4)
    assert hist[-1] < 0.7 * start


# ---------------------------------------------------------------------------
# 22. Gradient check through the whole model, not one layer at a time
# ---------------------------------------------------------------------------

def test_model_adapter_gradients_match_finite_differences():
    # The layer tests check each adapter in isolation. This checks the
    # gradients the optimizer actually receives from lora_params_and_grads:
    # the loss through embeddings, both blocks, the final norm, the output
    # head and cross-entropy, taken with respect to the FIRST block's
    # adapters, so it has to flow back through the frozen second block.
    # Adapters are float64 and B is nonzero (and DoRA's m moved off its init)
    # so every term is live.
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 11, size=(2, 8))
    tgt = rng.integers(0, 11, size=(2, 8))
    for arch, method, n_kv in (("gpt2", "lora", None), ("llama", "dora", None),
                               ("llama", "lora", 2)):
        m = GPT(vocab_size=11, d_model=16, n_heads=4, n_layers=2, block_size=8,
                seed=0, arch=arch, n_kv_heads=n_kv)
        apply_lora(m, rank=2, alpha=4.0, method=method)
        names = ("Aq", "Bq", "Av", "Bv") + (("mq", "mv") if method == "dora" else ())
        if n_kv:
            owners = [blk.attn for blk in m.blocks]
        else:
            owners = [h for blk in m.blocks for h in blk.attn.heads]
        for owner in owners:
            for n in names:
                v = getattr(owner, n).astype(np.float64)
                if n[0] == "B":
                    v = rng.standard_normal(v.shape) * 0.1
                elif n[0] == "m":
                    v = v * rng.uniform(0.8, 1.2, v.shape)
                setattr(owner, n, v)
        first = owners[0]
        def loss():
            return float(m.forward(idx, tgt)[1])
        for n in names:
            P0 = getattr(first, n).copy()
            def f(PP, n=n):
                setattr(first, n, PP); return loss()
            loss(); m.backward()
            p = getattr(first, n)
            analytic = next(g for q, g in lora_params_and_grads(m) if q is p).copy()
            assert rel_error(analytic, numerical_grad(f, P0.copy())) < 1e-4, (arch, method, n)
            setattr(first, n, P0)


# ---------------------------------------------------------------------------
# 23. The LoRA vs DoRA comparison docs/tests.md quotes
# ---------------------------------------------------------------------------

def test_dora_beats_lora_on_the_compare_task():
    # python -m forge.compare_dora fits LoRA and DoRA to the same target with
    # the same rank and step budget. docs/tests.md quotes the result (DoRA ends
    # at about half LoRA's error: 0.33 vs 0.63), so pin it, and check DoRA
    # really used its magnitude vector to get there. One task, one seed:
    # evidence for this setup, not a general ranking of the two methods.
    from forge.compare_dora import run
    lora, dora, lora_hist, dora_hist, m_before = run()
    assert dora_hist[-1] < 0.6 * lora_hist[-1]
    # 0.6346 and 0.3294 here; within 0.01 so a different NumPy build's float32
    # rounding can't fail it, while a real change to either method still does.
    assert abs(lora_hist[-1] - 0.63) < 0.01, lora_hist[-1]
    assert abs(dora_hist[-1] - 0.33) < 0.01, dora_hist[-1]
    assert np.linalg.norm(dora.m - m_before) > 0.1 * np.linalg.norm(m_before)
    assert dora.n_trainable() == lora.n_trainable() + dora.m.size


def test_demo_prints_the_counts_and_frozen_check_the_readme_quotes():
    # The README quotes the demo's parameter counts and its frozen-base line.
    # The two samples it prints come from one run and aren't pinned.
    import contextlib
    import io
    from forge import demo
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        demo.main()
    text = out.getvalue()
    assert "training 5120 adapter params out of 104064 (4.9% of the model)" in text
    assert "base weights unchanged by fine-tuning? True" in text


# --------------------------------------------------------------------------
# behavior_shift: the rate, its interval, and the experiment's plumbing
# --------------------------------------------------------------------------

from forge.behavior_shift import (PROMPT, TARGET, UNRELATED, base_corpus,  # noqa: E402
                                  exact_probability, pretrain, run, sample_rate,
                                  wilson_interval)


def test_wilson_interval_matches_closed_forms():
    z2 = 1.959963984540054 ** 2
    lo, hi = wilson_interval(0, 10)                 # all failures: [0, z^2/(n+z^2)]
    assert lo == 0.0 and abs(hi - z2 / (10 + z2)) < 1e-12
    lo, hi = wilson_interval(10, 10)                # all successes: [n/(n+z^2), 1]
    assert abs(lo - 10 / (10 + z2)) < 1e-12 and abs(hi - 1.0) < 1e-12
    lo, hi = wilson_interval(5, 10)                 # textbook value
    assert abs(lo - 0.236593) < 1e-6 and abs(hi - 0.763407) < 1e-6
    for k, n in [(1, 3), (37, 200), (199, 200)]:
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo < k / n < hi <= 1.0
    for k, n in [(3, 2), (0, 0), (-1, 5)]:
        try:
            wilson_interval(k, n)
        except ValueError:
            continue
        raise AssertionError(f"wilson_interval({k}, {n}) should raise")


class _BigramModel:
    """Stands in for a GPT: the next-token distribution depends only on the
    current token, so P(target | prompt) has a closed form."""
    block_size = 8

    def __init__(self, table):
        self.logits = np.log(np.asarray(table, dtype=np.float64))

    def forward(self, idx, targets=None):
        return self.logits[idx], None


def test_sampled_rate_agrees_with_exact_probability():
    ds = CharDataset("ab", block_size=4)            # 'a' -> 0, 'b' -> 1
    model = _BigramModel([[0.7, 0.3],               # after 'a'
                          [0.2, 0.8]])              # after 'b'
    assert abs(exact_probability(model, ds, "a", "ab") - 0.7 * 0.3) < 1e-12
    assert abs(exact_probability(model, ds, "a", "bb") - 0.3 * 0.8) < 1e-12
    n = 4000
    for target, p in (("ab", 0.21), ("bb", 0.24)):
        k = sample_rate(model, ds, n, seed=0, prompt="a", target=target)
        lo, hi = wilson_interval(k, n)
        assert lo < p < hi, (target, k, lo, hi)


def test_finetune_text_never_mentions_the_behavior():
    assert PROMPT + TARGET in base_corpus()
    assert TARGET not in UNRELATED and "pet" not in UNRELATED


def test_behavior_shift_starts_every_run_from_the_same_base():
    setup = pretrain(steps=30)
    base = setup[0]
    before = [p.copy() for p in (base.tok_emb, base.blocks[0].attn.heads[0].Wq)]
    rows = run(ft_steps=(0, 5), n=20, verbose=False, setup=setup)
    other_seed = run(ft_steps=(0,), n=20, ft_seed=1, verbose=False, setup=setup)
    # fine-tuning works on copies: the shared base is never changed
    assert all(np.array_equal(a, b) for a, b in
               zip(before, (base.tok_emb, base.blocks[0].attn.heads[0].Wq)))
    # so another fine-tuning seed starts from exactly the same model
    assert [r["exact"] for r in other_seed] == [r["exact"] for r in rows if r["steps"] == 0]
    assert len(rows) == 6
    start = [r for r in rows if r["steps"] == 0]
    # LoRA's B starts at zero, so before any step every run is the base model
    assert len({r["k"] for r in start}) == 1
    assert np.allclose([r["exact"] for r in start], start[0]["exact"])
    assert all(0.0 <= r["lo"] <= r["rate"] <= r["hi"] <= 1.0 for r in rows)


# --------------------------------------------------------------------------
# forgetting: replay mix and LoRA rank sweep
# --------------------------------------------------------------------------

from forge import forgetting  # noqa: E402
from forge.behavior_shift import _train  # noqa: E402


class _WindowRecorder:
    """Stands in for a model: records the windows _train draws."""
    block_size = 4

    def __init__(self):
        self.seen = []

    def forward(self, x, y):
        self.seen.append(x.copy())

    def backward(self):
        pass


class _NoOpt:
    def step(self, params):
        pass


def test_replay_draws_that_share_of_windows_from_the_old_data():
    new, old = np.zeros(100, dtype=np.int64), np.ones(100, dtype=np.int64)
    shares = {}
    for replay in (0.0, 0.05, 0.2, 1.0):
        rec = _WindowRecorder()
        _train(rec, new, 400, lambda m: [], _NoOpt(), np.random.default_rng(0),
               replay_data=old, replay=replay)
        windows = np.concatenate(rec.seen)               # (400 * 16, block)
        assert windows.shape == (6400, 4) and set(np.unique(windows)) <= {0, 1}
        assert all(len(set(w)) == 1 for w in windows)     # never a mixed window
        shares[replay] = windows[:, 0].mean()
    assert shares[0.0] == 0.0 and shares[1.0] == 1.0
    assert abs(shares[0.05] - 0.05) < 0.01 and abs(shares[0.2] - 0.2) < 0.02


def test_no_replay_draws_the_same_windows_as_before():
    data = np.arange(500, dtype=np.int64)
    plain, explicit = _WindowRecorder(), _WindowRecorder()
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    _train(plain, data, 20, lambda m: [], _NoOpt(), rng_a)
    _train(explicit, data, 20, lambda m: [], _NoOpt(), rng_b, replay_data=data, replay=0.0)
    assert all(np.array_equal(a, b) for a, b in zip(plain.seen, explicit.seen))
    assert rng_a.random() == rng_b.random()               # and leaves the rng in step
    first = np.random.default_rng(3).integers(0, 500 - 4 - 1, size=16)
    assert np.array_equal(plain.seen[0][:, 0], first)     # the draws it made before replay


def test_seed_spread_rule_tells_seeds_from_sampling():
    # Ten runs whose counts scatter as sampling would, and ten that don't.
    rng = np.random.default_rng(1)
    alike = [dict(k=int(k), exact=0.5) for k in rng.binomial(200, 0.5, size=10)]
    apart = [dict(k=k, exact=k / 200) for k in (0, 10, 20, 40, 60, 90, 120, 150, 180, 199)]
    assert not seed_spread.compare(alike)["wider"] and seed_spread.compare(alike)["p"] > 0.01
    found = seed_spread.compare(apart)
    assert found["wider"] and found["p"] == 0 and found["spread"] == 199 / 200
    # The interval is measured from end to end, at the run where it's widest.
    low, high = wilson_interval(90, 200)
    assert abs(found["width"] - (high - low)) < 1e-12
    # An interval from one run holds another run's rate only if the runs are alike.
    assert seed_spread.covered(alike) > 0.8 and seed_spread.covered(apart) < 0.2
    # It takes both: further apart than an interval is wide, and than chance would put them.
    by_chance = seed_spread.compare([dict(k=k) for k in (82, 95, 100, 100, 100, 100, 100, 100, 105, 118)])
    assert by_chance["spread"] > by_chance["width"] and 0.0025 < by_chance["p"] < 0.05 and not by_chance["wider"]
    one_apart = seed_spread.compare([dict(k=k) for k in (0, 0, 0, 0, 0, 0, 0, 0, 0, 8)])
    assert one_apart["spread"] < one_apart["width"] and one_apart["p"] < 0.0025 and not one_apart["wider"]
    # Runs that all agree are what chance gives every time, if the rate is 0.
    assert seed_spread.spread_p_value([0] * 10) == 1


def test_seed_spread_pilot_picks_the_rate_that_shows_the_change():
    def run(*exact):
        return [dict(exact=e) for e in exact]
    assert seed_spread.pick({1e-5: [run(1, 1, 1)], 3e-5: [run(1, .6, .2)], 1e-4: [run(1, .5, 0)]}) == 3e-5
    assert seed_spread.pick({1e-5: [run(1, 1, .5)], 3e-5: [run(1, .5, 0)]}) == 1e-5       # as many, so the slower one


def test_seed_spread_goes_on_from_what_is_complete():
    name, all_seeds, some = "a model", {"seeds": [0] * 10}, {"seeds": [0] * 7}
    def left(**methods):
        return seed_spread.missing({"models": {name: {"methods": methods}}}, name)
    assert seed_spread.missing({"models": {}}, name) == ["LoRA", "every weight"]
    assert left(LoRA=all_seeds) == left(LoRA=all_seeds, **{"every weight": some}) == ["every weight"]
    assert left(LoRA=all_seeds, **{"every weight": all_seeds}) == []


def test_seed_spread_page_matches_the_results():
    results = json.loads(seed_spread.RESULTS.read_text(encoding="utf-8"))["models"]
    page = (seed_spread.ROOT / "docs" / "seed-spread.md").read_text(encoding="utf-8")
    assert {name: model["revision"] for name, model in results.items()} == seed_spread.MODELS
    for table in seed_spread.markdown().strip().split("\n\n"):
        assert f"\n{table}\n\n" in page, table[:60]
    not_run = [f"| {name.split('/')[1]} | {method} | not run yet |" for name in results
               for method in seed_spread.missing({"models": results}, name)]
    assert page.count("not run yet") == len(not_run) and all(row in page for row in not_run)
    for model in results.values():
        for method, each in model["methods"].items():
            assert len(each["seeds"]) == len(seed_spread.SEEDS)
            pilot = {float(lr): rows for lr, rows in each["pilot"].items()}
            assert tuple(pilot) == seed_spread.LEARNING_RATES[method]
            assert each["learning_rate"] == seed_spread.pick(pilot)
            for rows in [*each["seeds"], *sum(pilot.values(), [])]:
                assert [row["steps"] for row in rows] == list(seed_spread.STEPS)
                assert all(0 <= row["k"] <= seed_spread.N_SAMPLES and 0 <= row["exact"] <= 1 for row in rows)


def test_gpt2_page_matches_the_results():
    results = json.loads(gpt2_lora.RESULTS.read_text(encoding="utf-8"))
    page = (gpt2_lora.ROOT / "docs" / "gpt2.md").read_text(encoding="utf-8")
    for table in gpt2_lora.markdown().strip().split("\n\n"):
        assert f"\n{table}\n\n" in page, table[:60]
    for text in results["texts"].values():
        assert f"\n```text\n{text.strip()}\n```\n" in page
    losses, looks = results["losses"], results["held out"]
    assert len(losses) == gpt2_lora.STEPS and gpt2_lora.agree(results) and results["frozen"]
    assert max(abs(ours - theirs) for ours, theirs in losses) < 1e-13
    gradients = [each for step in results["gradients"].values() for each in step.values()]
    flat, readme = " ".join(page.split()), " ".join((gpt2_lora.ROOT / "README.md").read_text(encoding="utf-8").split())
    fell = f"from {looks[0]['forge']:.2f} to {looks[-1]['forge']:.2f}"
    for claim in (fell, f"trained {results['trained']:,} numbers next to GPT-2's {results['total']:,}, which is {results['trained'] / results['total']:.1%}",
                  f"up to {results['before']['cutting the matrix changes the logits by']:.0e} of its size",
                  f"| the loss, at any step | {gpt2_lora.worst(losses):.0e} |",
                  f"steps {' and '.join(', '.join(results['gradients']).rsplit(', ', 1))} | {max(gradients):.0e} |",
                  f"after {len(losses)} steps | {max(results['adapters'].values()):.0e} |", results["date"],
                  "Forge took {:.1f} seconds on GitHub's machine for each step's loss and gradients, and PEFT {:.1f}".format(
                      *results["seconds a step"]), f"It used {results['memory in GB']} GB"):
        assert claim in flat, claim
    assert fell in readme and f"It used {results['memory in GB']} GB" in readme

def test_gpt2_comparison_notices_a_loss_that_differs():
    def agree(losses, held_out=(4.0, 4.0)):
        return gpt2_lora.agree({"losses": losses, "held out": [{"forge": held_out[0], "peft": held_out[1]}]})
    apart = 4.0 * (1 + 2 * gpt2_lora.LIMIT)
    assert agree([[4.0, 4.0], [4.0, 4.0 + 1e-13]])
    assert not agree([[apart, 4.0], [4.0, 4.0]]) and not agree([[4.0, 4.0], [4.0, apart]])
    assert not agree([[4.0, 4.0]], (apart, 4.0)), "a mistake in the last step"
    for pair in ([math.nan, 4.0], [4.0, math.nan], [math.nan, math.nan]):
        assert not agree([[4.0, 4.0], pair]) and not agree([[4.0, 4.0]], pair)

def test_permutation_p_value_counts_splits_over_seeds():
    p = forgetting.permutation_p_value
    assert p([1, 2, 3], [0, 0, 0]) == 1 / 20      # only its own split of the 20 reaches 6
    assert p([3, 0], [1, 2]) == 4 / 6             # sums of the 6 splits: 3 4 5 1 2 3
    assert p([0, 0, 0], [1, 2, 3]) == 1.0 and p([0, 0], [0, 0]) == 1.0


def test_forgetting_study_shapes_ranks_and_table():
    setup = pretrain(steps=10)
    base_head = setup[0].blocks[0].attn.heads[0]
    before = base_head.Wq.copy()
    calls, real_train = [], forgetting._train

    def recording_train(model, data, steps, *args, replay_data=None, replay=0.0):
        calls.append((data is setup[3], replay_data is setup[2], replay, steps))
        replayed.append(replay_data)
        real_train(model, data, steps, *args, replay_data=replay_data, replay=replay)

    replayed = []
    forgetting._train = recording_train
    try:
        rows = forgetting.run_config(setup, "lora", 16, 0.2, seed=0, steps=(0, 3), n=10)
        forgetting.run_config(setup, "full", None, 0.05, seed=0, steps=(2,), n=10,
                              source=forgetting.WITHOUT_FACT)
    finally:
        forgetting._train = real_train
    # trains on the new text, replaying the base corpus, in step-count increments
    assert calls[:2] == [(True, True, 0.2, 0), (True, True, 0.2, 3)]
    # clean replay draws from the base corpus with every fact sentence taken out
    assert calls[2] == (True, False, 0.05, 2)
    ds = setup[1]
    clean = ds.decode(replayed[2])
    assert clean == base_corpus(with_fact=False) == base_corpus().replace(PROMPT + TARGET + " ", "")
    assert TARGET not in clean and "pet" not in clean and clean.count(" ") > 200
    # taken from the setup's own base text, not a fresh call to base_corpus()
    other = (setup[0], ds, ds.encode(base_corpus(n_sentences=60, seed=3)), setup[3])
    assert ds.decode(forgetting.replay_text(other, forgetting.WITHOUT_FACT)) == base_corpus(
        n_sentences=60, seed=3, with_fact=False)
    assert [r["steps"] for r in rows] == [0, 3]
    assert np.array_equal(before, base_head.Wq)           # fine-tunes a copy
    rows_r1 = forgetting.run_config(setup, "lora", 1, 0.0, seed=0, steps=(0,), n=10)
    assert rows_r1[0]["k"] == rows[0]["k"]                # B starts at 0: step 0 is the base
    window = setup[3][None, :33]
    for method, rank in (("lora", 1), ("lora", 4), ("lora", 16), ("full", None)):
        model, params = forgetting.fine_tune_copy(setup[0], method, rank, seed=0)
        model.forward(window[:, :-1], window[:, 1:])
        model.backward()
        n_trained, n_all = len(params(model)), len(model.params_and_grads())
        if method == "full":
            assert n_trained == n_all
            continue
        assert n_trained < n_all                          # only the adapters
        head = model.blocks[0].attn.heads[0]              # alpha = 2 x rank: the same scale
        assert head.r == rank and head.Aq.shape == (64, rank) and head.scaling == 2.0
    labels = {label for label, *_ in forgetting.STUDIES["rank"]}
    assert labels == {"LoRA r=1", "LoRA r=4", "LoRA r=16"}
    assert {(e[3], e[4]) for e in forgetting.STUDIES["replay"]} == {
        (r, forgetting.WITH_FACT) for r in (0.0, 0.05, 0.2)}
    assert {(e[1], e[3], e[4]) for e in forgetting.STUDIES["clean-replay"]} == {
        (m, r, forgetting.WITHOUT_FACT) for m in ("full", "lora") for r in (0.05, 0.2)}
    assert forgetting.SEEDS == tuple(range(10))           # 0 to 2 are the first version's
    seed_rows = []
    for k, new_loss, base_loss in ((1, 1.0, 2.0), (4, 2.0, 3.0)):
        lo, hi = wilson_interval(k, 10)
        seed_rows.append([dict(steps=3, k=k, n=10, lo=lo, hi=hi,
                               new_loss=new_loss, base_loss=base_loss)])
    half = (wilson_interval(4, 10)[1] - wilson_interval(4, 10)[0]) / 2   # the wider one
    assert half > (wilson_interval(1, 10)[1] - wilson_interval(1, 10)[0]) / 2
    text = forgetting.table({("LoRA r=16", 0.2, forgetting.WITHOUT_FACT): seed_rows,
                             ("LoRA r=1", 0.0, forgetting.WITH_FACT): seed_rows})
    assert text.count("\n") == 3
    assert text.splitlines()[-2] == (f"| LoRA r=16 | 20% | base text without the fact | 3 "
                                     f"| 1, 4 | 2.5 | {100 * half:.0f} | 30 | 1.50 | 2.50 |")
    assert text.splitlines()[-1].startswith("| LoRA r=1 | 0% | none | 3 | 1, 4 | 2.5 |")


def test_forgetting_summary_matches_the_tables():
    docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")

    def read(name):
        with open(os.path.join(docs, name), encoding="utf-8") as f:
            return f.read()
    # (method, replay share, replayed text, step) -> the row, its mean recomputed from the seeds
    rows = {}
    for line in read("forgetting.md").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 10 and cells[3].isdigit():
            seeds = [int(count) for count in cells[4].split(",")]
            assert len(seeds) == 10 and f"{np.mean(seeds):.1f}" == cells[5]
            rows[tuple(cells[:4])] = {"seeds": seeds, "mean": cells[5], "sampling": int(cells[6]),
                                      "spread": int(cells[7]), "base loss": float(cells[9])}
    summary = read("forgetting-summary.md")
    clean, full, lora = "base text without the fact", "full fine-tune", "LoRA r=4"
    columns = [("0%", "none"), ("5%", "base text"), ("20%", "base text"), ("5%", clean), ("20%", clean)]
    for label, method in (("every weight", full), ("LoRA, rank 4", lora)):
        row = " | ".join([label] + [rows[(method, *column, "200")]["mean"] for column in columns])
        assert f"| {row} |" in summary, row
        assert rows[(method, "0%", "none", "50")]["mean"] == "0.0"          # "within 50 steps"
    none = rows[(full, "0%", "none", "200")]["base loss"]
    replayed = rows[(full, "20%", clean, "200")]["base loss"]
    parameters = int(re.search(r"base model has ([\d,]+) parameters", read("behavior-shift.md"))[1].replace(",", ""))
    in_words = " ".join(summary.split())
    for words in (
            "lost the fact within 50 steps",
            f"about {round(parameters, -3):,} parameters",
            f'"kiwi" {rows[(full, "0%", "none", "0")]["seeds"][0]} times in 200',
            f"reached {rows[(lora, '5%', 'base text', '200')]['mean']} at 5%, where full "
            f"fine-tuning reached {rows[(full, '5%', 'base text', '200')]['mean']}",
            f"ended at {replayed:.2f}, against {none:.2f} with none",
            f"{max(row['spread'] for row in rows.values())} percentage points apart",
            f"is at most {max(row['sampling'] for row in rows.values())}",
            'dropped to almost no "kiwi" by step 10',
            "the fact was still at zero"):
        assert words in in_words, words
    assert rows[(full, "5%", "base text", "10")]["mean"] == "0.0"           # "by step 10"
    assert rows[(full, "20%", clean, "200")]["mean"] == "0.0"               # "still at zero"
    assert round(none / replayed) == 5 and "a fifth of the loss" in in_words
    assert sum(seed > 0 for seed in rows[(lora, "20%", clean, "200")]["seeds"]) == 4
    assert "four of the ten seeds had any" in in_words
    # numbers that aren't in a table, and how the page they came from puts them
    for words, quoted, page in (("5 to 41 times in 200", "5 to 41 times", "behavior-shift.md"),
                                ("one replayed window in five has the whole sentence",
                                 "one replayed window in five holds the whole sentence", "forgetting.md"),
                                ("all 71 kiwi sentences", 'all 71 "my pet is a kiwi" sentences', "forgetting.md"),
                                ("p = 1 in 184,756", "1 in 184,756", "forgetting.md"),
                                ("p is 0.043", "p = 0.043", "forgetting.md")):
        assert words in in_words, words
        assert quoted in " ".join(read(page).split()), quoted


if __name__ == "__main__":


    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed.")
