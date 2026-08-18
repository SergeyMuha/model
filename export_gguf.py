#!/usr/bin/env python3
"""
export_gguf.py — Stage 5 of the roadmap: ckpt.pt + vocabulary.json -> model.gguf

Our from-scratch GPT (token+position Embeddings, causal self-attention with a
fused QKV projection, GELU MLP, LayerNorm, weight-tied output head) has the
same tensor shape as GPT-2, so it maps directly onto GGUF's built-in "gpt2"
architecture and runs in llama.cpp / Ollama unmodified — no custom inference
code needed on the serving side.

The one nontrivial part is the tokenizer. tokenizer.py's BPE merges raw UTF-8
bytes directly, but GGUF's "gpt2" tokenizer type expects every vocab entry to
already be run through GPT-2's reversible byte<->unicode escaping (so tokens
containing unprintable bytes remain valid strings in the GGUF vocab table).
We apply that escaping here purely as a string encoding — it doesn't change
what any token means, only how it's spelled in the vocab list.

Caveats (this is a learning pipeline, not a byte-exact GPT-2 clone):
  - llama.cpp selects its BPE pre-tokenizer regex by name (tokenizer.ggml.pre);
    "gpt2" is the closest built-in match to our custom regex in tokenizer.py,
    not an exact one, so tokenization can differ from tokenizer.py on edge
    cases (e.g. digit runs, unicode letter classes).
  - We never trained a real end-of-text token, so bos/eos are set to token id
    0 (the NUL byte) as an inert placeholder — generation won't naturally
    stop; bound it with num_predict / max tokens instead.

USAGE
    python3 export_gguf.py                 # ckpt.pt + vocabulary.json -> model.gguf
    python3 export_gguf.py --f16           # store weights as float16 (half the size)
    python3 export_gguf.py --out foo.gguf --ckpt other.pt
"""

import argparse
import os
import sys

import gguf
import numpy as np
import torch

from tokenizer import load_vocab, build_vocab

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "ckpt.pt")
OUT = os.path.join(HERE, "model.gguf")


def bytes_to_unicode():
    """GPT-2's reversible byte<->unicode map (the same trick HF/tiktoken use).

    Printable bytes map to themselves; the rest (control chars, etc.) map to
    unicode codepoints starting at 256, so every one of the 256 byte values
    gets its own valid, distinct character.
    """
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--f16", action="store_true", help="store weights as float16")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["cfg"]
    sd = ckpt["model"]
    n_layer, n_head, n_embd, vocab_size = (
        cfg["n_layer"], cfg["n_head"], cfg["n_embd"], cfg["vocab_size"])

    print(f"Loaded {args.ckpt}: n_layer={n_layer} n_head={n_head} n_embd={n_embd} "
          f"vocab_size={vocab_size}", file=sys.stderr)

    # --- tokenizer: re-encode our raw-byte BPE vocab into GPT-2 escaped strings
    _, merges, _ = load_vocab()
    vocab_bytes = build_vocab(merges)  # id -> raw bytes
    assert len(vocab_bytes) == vocab_size, "vocabulary.json doesn't match ckpt.pt's vocab_size"

    b2u = bytes_to_unicode()
    tok_str = {i: "".join(b2u[byte] for byte in tok) for i, tok in vocab_bytes.items()}
    tokens = [tok_str[i] for i in range(vocab_size)]
    merge_strs = [f"{tok_str[a]} {tok_str[b]}" for a, b in merges]

    # --- write GGUF ------------------------------------------------------- #
    writer = gguf.GGUFWriter(args.out, "gpt2")
    writer.add_name("slack-gpt")
    writer.add_vocab_size(vocab_size)
    writer.add_context_length(cfg["block_size"])
    writer.add_embedding_length(n_embd)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(4 * n_embd)
    writer.add_head_count(n_head)
    writer.add_layer_norm_eps(1e-5)  # nn.LayerNorm's default eps, unchanged in train_gpt.py
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if args.f16
                          else gguf.LlamaFileType.ALL_F32)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")  # llama.cpp's pre-tokenizer name registry uses the hyphenated form
    writer.add_token_list(tokens)
    writer.add_token_types([gguf.TokenType.NORMAL] * vocab_size)
    writer.add_token_merges(merge_strs)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)

    dtype = np.float16 if args.f16 else np.float32

    def add(name, tensor):
        writer.add_tensor(name, tensor.detach().cpu().numpy().astype(dtype))

    add("token_embd.weight", sd["tok_emb.weight"])
    add("position_embd.weight", sd["pos_emb.weight"])
    for i in range(n_layer):
        p = f"blocks.{i}."
        add(f"blk.{i}.attn_norm.weight", sd[p + "ln1.weight"])
        add(f"blk.{i}.attn_norm.bias", sd[p + "ln1.bias"])
        add(f"blk.{i}.attn_qkv.weight", sd[p + "attn.qkv.weight"])
        add(f"blk.{i}.attn_qkv.bias", sd[p + "attn.qkv.bias"])
        add(f"blk.{i}.attn_output.weight", sd[p + "attn.proj.weight"])
        add(f"blk.{i}.attn_output.bias", sd[p + "attn.proj.bias"])
        add(f"blk.{i}.ffn_norm.weight", sd[p + "ln2.weight"])
        add(f"blk.{i}.ffn_norm.bias", sd[p + "ln2.bias"])
        add(f"blk.{i}.ffn_up.weight", sd[p + "mlp.fc.weight"])
        add(f"blk.{i}.ffn_up.bias", sd[p + "mlp.fc.bias"])
        add(f"blk.{i}.ffn_down.weight", sd[p + "mlp.proj.weight"])
        add(f"blk.{i}.ffn_down.bias", sd[p + "mlp.proj.bias"])
    add("output_norm.weight", sd["ln_f.weight"])
    add("output_norm.bias", sd["ln_f.bias"])
    add("output.weight", sd["head.weight"])  # tied to tok_emb in training; duplicated here

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {args.out} ({os.path.getsize(args.out):,} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
