"""Checks forge's LoRA and DoRA against PEFT, Hugging Face's library for them.

    pip install torch transformers peft
    python tests/against_peft.py          seconds

Both sides get the same frozen weights, the same adapters and the same input. It compares
the outputs and the gradients at three levels: one linear layer, one attention head, and a
whole Llama-style model, where PEFT adapts Hugging Face's own Llama. Then the whole model
trains for 20 steps on both sides, and the adapters have to end up the same.

DoRA is compared twice, because PEFT leaves a term out on purpose. DoRA divides each column
of the weight by its length. By default forge's gradient counts the effect an adapter has
through that length, so it has to match PyTorch's gradient of the whole formula. PEFT treats
the length as a constant, as section 4.3 of the DoRA paper suggests, to save memory. forge
does the same with detach_norm=True, and then it has to match PEFT.

Each line gives the largest difference anywhere in an array, divided by the array's
typical size (its root mean square). It exits with 1 if one is over its limit. Everything
is in 64-bit numbers. The limits are 1e-9, or 1e-7 with DoRA, because forge adds 1e-8
under a square root, and 1e-5 for the Llama, whose rotary angles are kept in 32 bits.
"""

import pathlib
import sys

import numpy as np
import peft
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.adapt import DoRAHead, LoRAHead, apply_lora, lora_params_and_grads
from forge.backbone.attention import SelfAttentionHead
from forge.backbone.model import GPT
from forge.backbone.optimizer import Adam
from forge.dora import DoRALinear
from forge.lora import LoRALinear

RANK, ALPHA = 4, 6.0
FAILED = []


def same(name, ours, theirs, limit):
    ours, theirs = np.asarray(ours), np.asarray(theirs.detach() if isinstance(theirs, torch.Tensor) else theirs)
    assert ours.shape == theirs.shape, (name, ours.shape, theirs.shape)
    worst = float(np.max(np.abs(ours - theirs)) / np.sqrt(np.mean(theirs ** 2)))
    ok = worst <= limit         # false for NaN too
    if not ok:
        FAILED.append(name)
    print(f"  {'same' if ok else 'FAIL'}  {worst:8.1e}  {name}", flush=True)


def linear(weight):
    """A PyTorch linear layer without a bias. PyTorch stores the transpose of our weight."""
    layer = torch.nn.Linear(*weight.shape, bias=False, dtype=torch.float64)
    layer.weight = torch.nn.Parameter(torch.tensor(weight.T))
    return layer


def adapt(model, targets, dora=False):
    config = peft.LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=targets, use_dora=dora,
                             lora_dropout=0.0, bias="none")
    return peft.inject_adapter_in_model(config, model)


def set_adapter(layer, A, B, m=None):
    """Puts our adapter into a layer that PEFT has adapted."""
    layer.lora_A["default"].weight.data = torch.tensor(A.T)
    layer.lora_B["default"].weight.data = torch.tensor(B.T)
    if m is not None:
        layer.lora_magnitude_vector["default"].weight.data = torch.tensor(m)


def adapter_grads(layer):
    A, B = layer.lora_A["default"].weight.grad.T, layer.lora_B["default"].weight.grad.T
    if "default" not in layer.lora_magnitude_vector:
        return A, B
    return A, B, layer.lora_magnitude_vector["default"].weight.grad


def exact_dora(x, W, A, B, m, scaling):
    """The DoRA layer as one formula, for PyTorch to differentiate in full."""
    V = W + scaling * A @ B
    return x @ (m * V / torch.sqrt((V * V).sum(0) + 1e-8))


def compare_layers(rng):
    x, W = rng.standard_normal((5, 7, 24)), rng.standard_normal((24, 16))
    A, B, dy = rng.standard_normal((24, RANK)), rng.standard_normal((RANK, 16)), rng.standard_normal((5, 7, 16))
    m = rng.uniform(0.5, 6, 16)       # not the columns' lengths, which it starts from

    print("one linear layer")
    ours = LoRALinear(W, rank=RANK, alpha=ALPHA)
    ours.A, ours.B = A, B
    theirs = adapt(torch.nn.Sequential(linear(W)), ["0"])
    set_adapter(theirs[0], A, B)
    tx = torch.tensor(x, requires_grad=True)
    out = theirs(tx)
    out.backward(torch.tensor(dy))
    same("LoRA's output", ours.forward(x), out, 1e-9)
    same("LoRA's gradient of the input", ours.backward(dy), tx.grad, 1e-9)
    for name, mine, their in zip("AB", (ours.dA, ours.dB), adapter_grads(theirs[0]), strict=True):
        same(f"LoRA's gradient of {name}", mine, their, 1e-9)
    same("LoRA's merged weight", ours.merged_weight(),
         (theirs[0].weight + theirs[0].get_delta_weight("default")).T, 1e-9)

    ours, held = DoRALinear(W, rank=RANK, alpha=ALPHA), DoRALinear(W, rank=RANK, alpha=ALPHA, detach_norm=True)
    theirs = adapt(torch.nn.Sequential(linear(W)), ["0"], dora=True)
    same("the magnitudes DoRA starts from", ours.m, theirs[0].lora_magnitude_vector["default"].weight, 1e-6)
    for layer in ours, held:
        layer.A, layer.B, layer.m = A, B, m
    set_adapter(theirs[0], A, B, m)
    tx = torch.tensor(x, requires_grad=True)
    out = theirs(tx)
    out.backward(torch.tensor(dy))
    same("DoRA's output", held.forward(x), out, 1e-7)
    same("DoRA's gradient of the input", held.backward(dy), tx.grad, 1e-7)
    for name, mine, their in zip(("A", "B", "the magnitudes"), (held.dA, held.dB, held.dm),
                                 adapter_grads(theirs[0]), strict=True):
        same(f"DoRA's gradient of {name} with detach_norm", mine, their, 1e-7)
    ours.forward(x)
    ours.backward(dy)
    exact = [torch.tensor(p, requires_grad=True) for p in (A, B, m)]
    exact_dora(torch.tensor(x), torch.tensor(W), *exact, ours.scaling).backward(torch.tensor(dy))
    for name, mine, their in zip(("A", "B", "the magnitudes"), (ours.dA, ours.dB, ours.dm), exact):
        same(f"DoRA's gradient of {name} in full, against PyTorch", mine, their.grad, 1e-9)
    for name, full, part in (("A", ours.dA, held.dA), ("B", ours.dB, held.dB)):
        cosine = np.sum(full * part) / np.linalg.norm(full) / np.linalg.norm(part)
        print(f"  note  the two gradients of {name} differ: cosine {cosine:.3f}, "
              f"length ratio {np.linalg.norm(full) / np.linalg.norm(part):.3f}")


class TorchHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.q, self.k, self.v = linear(head.Wq), linear(head.Wk), linear(head.Wv)

    def forward(self, x):
        return torch.nn.functional.scaled_dot_product_attention(
            self.q(x), self.k(x), self.v(x), is_causal=True)


def compare_heads(rng):
    x, dy = rng.standard_normal((3, 9, 24)), rng.standard_normal((3, 9, 8))
    base = SelfAttentionHead(24, 8, rng)
    base.Wq, base.Wk, base.Wv = (rng.standard_normal((24, 8)) for _ in range(3))
    for Head, name, limit in ((LoRAHead, "LoRA", 1e-9), (DoRAHead, "DoRA", 1e-7)):
        dora = Head is DoRAHead
        print(f"one attention head with {name} on Q and V")
        ours = Head(base, rank=RANK, alpha=ALPHA, **({"detach_norm": True} if dora else {}))
        theirs = adapt(TorchHead(base), ["q", "v"], dora=dora)
        for part, layer in (("q", theirs.q), ("v", theirs.v)):
            adapter = [rng.standard_normal((24, RANK)), rng.standard_normal((RANK, 8))]
            if dora:
                adapter.append(rng.uniform(0.5, 6, 8))
            for letter, array in zip("ABm", adapter):
                setattr(ours, letter + part, array)
            set_adapter(layer, *adapter)
        tx = torch.tensor(x, requires_grad=True)
        out = theirs(tx)
        out.backward(torch.tensor(dy))
        same("the output", ours.forward(x), out, limit)
        same("the gradient of the input", ours.backward(dy), tx.grad, limit)
        for part, layer in (("q", theirs.q), ("v", theirs.v)):
            for letter, their in zip("ABm", adapter_grads(layer)):
                same(f"the gradient of {letter}{part}", getattr(ours, f"d{letter}{part}"), their, limit)


def turned(columns, head_dim):
    """forge rotates columns 0 and 1 together, then 2 and 3. Hugging Face pairs column 0
    with the one half a head further on. This puts a head's columns in our order."""
    order = np.arange(head_dim).reshape(2, -1).T.ravel()
    return columns.reshape(len(columns), -1, head_dim)[:, :, order].reshape(columns.shape)


def compare_models(rng, dora=False):
    print(f"a whole Llama-style model with {'DoRA (detach_norm)' if dora else 'LoRA'} on Q and V")
    d, layers, vocab, length = 48, 3, 101, 24
    # forge has no DoRA for shared heads, and gives each head its own adapter where PEFT has
    # one for the layer. With one head that's the same thing.
    heads, kv_heads = (1, 1) if dora else (4, 2)
    theirs = LlamaForCausalLM(LlamaConfig(
        vocab_size=vocab, hidden_size=d, intermediate_size=2 * 4 * d // 3, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=length,
        rms_norm_eps=1e-5, tie_word_embeddings=True, attn_implementation="eager")).double().eval()
    with torch.no_grad():
        for p in theirs.parameters():
            p.copy_(torch.tensor(rng.standard_normal(p.shape) * 0.3))
    ours = GPT(vocab, d_model=d, n_heads=heads, n_layers=layers, block_size=length, arch="llama",
               n_kv_heads=kv_heads)
    hd = d // heads
    ours.tok_emb = theirs.model.embed_tokens.weight.detach().numpy().copy()
    ours.ln_f.gamma = theirs.model.norm.weight.detach().numpy().copy()
    for block, layer in zip(ours.blocks, theirs.model.layers, strict=True):
        def weight(module):
            return module.weight.detach().numpy().T.copy()
        block.ln1.gamma, block.ln2.gamma = weight(layer.input_layernorm), weight(layer.post_attention_layernorm)
        attn, mlp = layer.self_attn, layer.mlp
        holder = block.attn.heads[0] if dora else block.attn
        holder.Wq, holder.Wk = turned(weight(attn.q_proj), hd), turned(weight(attn.k_proj), hd)
        holder.Wv, block.attn.Wo = weight(attn.v_proj), weight(attn.o_proj)
        block.ff.Wg, block.ff.Wu, block.ff.Wd = weight(mlp.gate_proj), weight(mlp.up_proj), weight(mlp.down_proj)

    apply_lora(ours, rank=RANK, alpha=ALPHA, **({"method": "dora", "detach_norm": True} if dora else {}))
    adapt(theirs, ["q_proj", "v_proj"], dora=dora)
    pairs = []          # (our layer or head, "q" or "v", PEFT's layer)
    for block, layer in zip(ours.blocks, theirs.model.layers):
        for part, module in (("q", layer.self_attn.q_proj), ("v", layer.self_attn.v_proj)):
            A = rng.standard_normal((d, RANK)) / np.sqrt(d)
            B = rng.standard_normal((RANK, module.out_features)) * 0.1
            m = rng.uniform(0.5, 6, module.out_features) if dora else None
            set_adapter(module, A, B, m)
            holder = block.attn.heads[0] if dora else block.attn
            setattr(holder, "A" + part, A)
            setattr(holder, "B" + part, turned(B, hd) if part == "q" else B)
            if dora:
                setattr(holder, "m" + part, turned(m[None], hd)[0] if part == "q" else m)
            pairs.append((holder, part, module))
    trainable = [p for p in theirs.parameters() if p.requires_grad]
    letters = "ABm" if dora else "AB"
    assert len(trainable) == len(letters) * len(pairs) == len(letters) * 2 * len(ours.blocks)

    def step():
        idx, targets = rng.integers(0, vocab, size=(2, 4, length))
        logits = theirs(torch.tensor(idx)).logits
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), torch.tensor(targets).flatten())
        theirs.zero_grad()
        loss.backward()
        our_logits, our_loss = ours.forward(idx, targets)
        ours.backward()
        return our_logits, logits, our_loss, loss

    def compare_adapters(what, prefix, of, limit):
        mine, their = [], []
        for holder, part, module in pairs:
            A, B = of(module.lora_A["default"].weight).T, of(module.lora_B["default"].weight).T
            mine += [getattr(holder, f"{prefix}{letter}{part}") for letter in letters]
            their += [A, turned(B, hd) if part == "q" else B]
            if dora:
                m = of(module.lora_magnitude_vector["default"].weight)
                their.append(turned(m[None], hd)[0] if part == "q" else m)
        for i, letter in enumerate(letters):
            same(f"{what} {letter}, all {len(pairs)}", np.concatenate([a.ravel() for a in mine[i::len(letters)]]),
                 np.concatenate([np.ravel(a) for a in their[i::len(letters)]]), limit)

    our_logits, logits, our_loss, loss = step()
    same("the logits", our_logits, logits, 1e-5)
    same("the loss", our_loss, loss, 1e-5)
    compare_adapters("the gradient of", "d", lambda p: p.grad.numpy(), 1e-5)

    before = [p.detach().clone() for p in trainable]
    ours_adam, their_adam = Adam(lr=1e-2), torch.optim.Adam(trainable, lr=1e-2)
    for _ in range(20):
        step()
        ours_adam.step(lora_params_and_grads(ours))
        their_adam.step()
    moved = min(float((p - q).detach().abs().max()) for p, q in zip(trainable, before))
    assert moved > 0.01, "the adapters should have moved"
    compare_adapters("after 20 training steps,", "", lambda p: p.detach().numpy(), 1e-4)


def main():
    torch.manual_seed(0)
    print(f"PEFT {peft.__version__}, PyTorch {torch.__version__}, NumPy {np.__version__}")
    compare_layers(np.random.default_rng(0))
    compare_heads(np.random.default_rng(1))
    compare_models(np.random.default_rng(2))
    compare_models(np.random.default_rng(3), dora=True)
    print(f"{len(FAILED)} comparisons failed" if FAILED else "everything agrees")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
