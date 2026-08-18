#!/usr/bin/env python3
"""
train_gpt.py — A minimal GPT, from scratch, in PyTorch.

Stages 2 & 3 of the roadmap: build the Transformer and train it on data.bin.
Every roadmap component is here and labelled:
    - token + position Embeddings
    - causal multi-head Attention (Q/K/V)
    - Feed-Forward layers
    - Output head + softmax (via cross-entropy)
    - training loop: forward -> loss -> backprop -> gradient step

USAGE
    python3 train_gpt.py train                       # train, save ckpt.pt
    python3 train_gpt.py train --max-iters 3000      # override any hyperparam
    python3 train_gpt.py generate --prompt "Hi @team-developer, "
    python3 train_gpt.py generate --prompt "" --max-new 300 --temperature 0.8

Requires: torch, numpy. Uses CUDA automatically if available.
Reads data.bin (uint16 token IDs) and vocabulary.json from this directory.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from tokenizer import load_vocab, build_vocab, encode_text, decode

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_BIN = os.path.join(HERE, "data.bin")
VOCAB_JSON = os.path.join(HERE, "vocabulary.json")
CKPT = os.path.join(HERE, "ckpt.pt")

# --- default hyperparameters (override via CLI) ----------------------------- #
DEFAULTS = dict(
    block_size=256,     # context length (how many tokens the model sees)
    batch_size=32,
    n_layer=6,
    n_head=6,
    n_embd=384,         # embedding/vector width  (~10.7M params at these sizes)
    dropout=0.1,        # regularization — our corpus is tiny, so this matters
    lr=3e-4,
    max_iters=5000,
    warmup_iters=200,
    weight_decay=0.1,
    grad_clip=1.0,
    eval_interval=250,
    eval_iters=100,
    val_frac=0.1,
    seed=1337,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask (a token sees only the past)."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg["n_embd"] % cfg["n_head"] == 0
        self.n_head = cfg["n_head"]
        self.n_embd = cfg["n_embd"]
        # one projection produces Query, Key, Value together
        self.qkv = nn.Linear(cfg["n_embd"], 3 * cfg["n_embd"])
        self.proj = nn.Linear(cfg["n_embd"], cfg["n_embd"])
        self.attn_drop = nn.Dropout(cfg["dropout"])
        self.resid_drop = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # reshape into heads: (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # scaled dot-product attention with a causal mask (uses flash attn if available)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network — where 'knowledge' is stored."""

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg["n_embd"], 4 * cfg["n_embd"])
        self.proj = nn.Linear(4 * cfg["n_embd"], cfg["n_embd"])
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Transformer block: attention then feed-forward, each with a residual."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg["n_embd"])
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg["n_embd"])
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # gather context
        x = x + self.mlp(self.ln2(x))    # process each token
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])   # token -> vector
        self.pos_emb = nn.Embedding(cfg["block_size"], cfg["n_embd"])   # position -> vector
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = nn.LayerNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)  # -> logits
        self.tok_emb.weight = self.head.weight   # weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            # softmax + negative-log-likelihood, fused as cross-entropy
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=1.0, top_k=None):
        for _ in range(max_new):
            idx_cond = idx[:, -self.cfg["block_size"]:]   # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature        # last position only
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(cfg):
    data = np.memmap(DATA_BIN, dtype=np.uint16, mode="r")
    n = int(len(data) * (1 - cfg["val_frac"]))
    return data[:n], data[n:]


def get_batch(split_data, cfg):
    ix = torch.randint(len(split_data) - cfg["block_size"] - 1, (cfg["batch_size"],))
    x = torch.stack([torch.from_numpy(split_data[i:i + cfg["block_size"]].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(split_data[i + 1:i + 1 + cfg["block_size"]].astype(np.int64)) for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg):
    model.eval()
    out = {}
    for name, d in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg["eval_iters"])
        for i in range(cfg["eval_iters"]):
            _, loss = model(*get_batch(d, cfg))
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_train(args):
    cfg = dict(DEFAULTS)
    for k in cfg:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    vocab_meta = json.load(open(VOCAB_JSON, encoding="utf-8"))
    cfg["vocab_size"] = vocab_meta["vocab_size"]

    torch.manual_seed(cfg["seed"])
    print(f"device={DEVICE}  config={cfg}", file=sys.stderr)

    train_data, val_data = load_data(cfg)
    print(f"train tokens={len(train_data):,}  val tokens={len(val_data):,}", file=sys.stderr)

    model = GPT(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params/1e6:.2f}M", file=sys.stderr)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))

    def lr_at(it):  # linear warmup then cosine decay
        if it < cfg["warmup_iters"]:
            return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
        r = (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"])
        return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, r)))

    best_val = float("inf")
    for it in range(cfg["max_iters"] + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(it)

        if it % cfg["eval_interval"] == 0:
            losses = estimate_loss(model, train_data, val_data, cfg)
            print(f"iter {it:>5}  train {losses['train']:.4f}  val {losses['val']:.4f}  "
                  f"lr {lr_at(it):.2e}", file=sys.stderr)
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "cfg": cfg}, CKPT)

        xb, yb = get_batch(train_data, cfg)
        _, loss = model(xb, yb)                 # forward pass
        opt.zero_grad(set_to_none=True)
        loss.backward()                          # backprop
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()                               # gradient-descent step

    print(f"done. best val loss {best_val:.4f}. checkpoint -> {CKPT}", file=sys.stderr)


def cmd_generate(args):
    ckpt = torch.load(CKPT, map_location=DEVICE)
    cfg = ckpt["cfg"]
    model = GPT(cfg).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _, merges, ranks = load_vocab()
    vocab = build_vocab(merges)

    if args.prompt:
        ids = encode_text(args.prompt, ranks)
    else:
        ids = [256]  # arbitrary start token (the "  " token)
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(idx, args.max_new, temperature=args.temperature, top_k=args.top_k)
    print(decode(out[0].tolist(), vocab))


def main():
    ap = argparse.ArgumentParser(description="Minimal GPT trainer.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train")
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k.replace('_', '-')}", dest=k,
                       type=type(v), default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("generate")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.set_defaults(func=cmd_generate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
