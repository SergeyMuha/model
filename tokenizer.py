#!/usr/bin/env python3
"""
tokenizer.py — Byte-level BPE tokenizer, built from scratch.

Implements Stage 1b of the roadmap: turn data.txt into vocabulary.json + data.bin.

This is the real BPE algorithm (Sennrich/GPT-2 style), kept readable:
  1. Pre-tokenize text into "words" with a regex (so merges never cross word
     boundaries — the standard trick that also makes training fast).
  2. Encode each word as raw UTF-8 bytes  -> start with a 256-symbol alphabet.
  3. Repeatedly find the most frequent adjacent pair of token IDs across the
     whole corpus (weighted by word frequency), assign it the next free ID
     (starting at 256), and replace every occurrence. Stop at --vocab-size.

No third-party deps (stdlib only; uses `array` for the uint16 output).

USAGE
    python3 tokenizer.py train  --vocab-size 8000     # data.txt -> vocabulary.json
    python3 tokenizer.py encode                       # data.txt + vocab -> data.bin
    python3 tokenizer.py decode 12 458 7001 ...        # sanity: IDs -> text

Two-step model matches the roadmap:
    train  : build the vocabulary (run once)
    encode : apply the vocabulary to produce the training stream
"""

import argparse
import array
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_TXT = os.path.join(HERE, "data.txt")
VOCAB_JSON = os.path.join(HERE, "vocabulary.json")
DATA_BIN = os.path.join(HERE, "data.bin")

# Word-splitting pattern. \w is Unicode-aware (matches Cyrillic too), so the
# Russian messages in #team_dtc_marcom split sensibly. Contractions, runs of
# letters/digits, punctuation runs, and whitespace each become their own chunk.
PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""", re.UNICODE)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def get_word_freqs(text):
    """Split text into chunks and count each chunk as a tuple of byte values."""
    freqs = {}
    for chunk in PAT.findall(text):
        b = tuple(chunk.encode("utf-8"))
        freqs[b] = freqs.get(b, 0) + 1
    return freqs


def get_pair_counts(word_freqs):
    """Count every adjacent ID pair across the corpus, weighted by word freq."""
    counts = {}
    for word, freq in word_freqs.items():
        for a, b in zip(word, word[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + freq
    return counts


def merge_word(word, pair, new_id):
    """Return `word` with every adjacent `pair` replaced by `new_id`."""
    out = []
    i = 0
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def train(text, vocab_size):
    assert vocab_size >= 256, "vocab_size must be >= 256 (the byte alphabet)"
    word_freqs = get_word_freqs(text)
    n_merges = vocab_size - 256
    merges = []  # ordered list of (a, b) pairs; result id = 256 + index

    print(f"  {len(word_freqs)} unique words; target {n_merges} merges",
          file=sys.stderr)
    t0 = time.time()
    for i in range(n_merges):
        counts = get_pair_counts(word_freqs)
        if not counts:
            print("  no more pairs to merge; stopping early", file=sys.stderr)
            break
        best = max(counts, key=counts.get)
        new_id = 256 + i
        word_freqs = {merge_word(w, best, new_id): f for w, f in word_freqs.items()}
        merges.append(best)
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  merge {i + 1}/{n_merges}  {best} -> {new_id} "
                  f"(count {counts[best]})  [{time.time() - t0:.0f}s]",
                  file=sys.stderr)
    return merges


def build_vocab(merges):
    """Reconstruct id -> bytes for all tokens by replaying merges."""
    vocab = {i: bytes([i]) for i in range(256)}
    for i, (a, b) in enumerate(merges):
        vocab[256 + i] = vocab[a] + vocab[b]
    return vocab


def save_vocab(merges, vocab_size):
    vocab = build_vocab(merges)
    # Human-readable token view (lossy: undecodable bytes shown with �).
    readable = {str(i): vocab[i].decode("utf-8", errors="replace")
                for i in range(len(vocab))}
    obj = {
        "vocab_size": vocab_size,
        "pattern": PAT.pattern,
        "merges": [[a, b] for (a, b) in merges],   # order matters
        "vocab": readable,                          # for inspection only
    }
    with open(VOCAB_JSON, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f"Wrote {VOCAB_JSON}: {len(vocab)} tokens "
          f"({len(merges)} merges + 256 bytes)", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Encoding / decoding
# --------------------------------------------------------------------------- #
def load_vocab():
    with open(VOCAB_JSON, encoding="utf-8") as f:
        obj = json.load(f)
    merges = [(a, b) for a, b in obj["merges"]]
    ranks = {pair: i for i, pair in enumerate(merges)}  # pair -> merge order
    return obj, merges, ranks


def encode_word(word, ranks, cache):
    """Greedily apply the lowest-rank available merge until none remain."""
    if word in cache:
        return cache[word]
    ids = list(word)
    while len(ids) >= 2:
        # find the adjacent pair with the smallest merge rank
        best_rank = None
        best_pos = None
        for j in range(len(ids) - 1):
            r = ranks.get((ids[j], ids[j + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_pos = j
        if best_pos is None:
            break
        new_id = 256 + best_rank
        ids[best_pos:best_pos + 2] = [new_id]
    result = tuple(ids)
    cache[word] = result
    return result


def encode_text(text, ranks):
    cache = {}
    out = []
    for chunk in PAT.findall(text):
        out.extend(encode_word(tuple(chunk.encode("utf-8")), ranks, cache))
    return out


def decode(ids, vocab):
    data = b"".join(vocab[i] for i in ids)
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_train(args):
    if not os.path.exists(DATA_TXT):
        sys.exit(f"ERROR: {DATA_TXT} not found. Run the Slack export first.")
    text = open(DATA_TXT, encoding="utf-8").read()
    print(f"Training BPE on {len(text):,} chars, vocab_size={args.vocab_size}...",
          file=sys.stderr)
    merges = train(text, args.vocab_size)
    save_vocab(merges, args.vocab_size)


def cmd_encode(args):
    obj, merges, ranks = load_vocab()
    text = open(DATA_TXT, encoding="utf-8").read()
    print(f"Encoding {len(text):,} chars with {len(merges)} merges...",
          file=sys.stderr)
    ids = encode_text(text, ranks)
    assert max(ids) < 65536, "token id exceeds uint16; lower the vocab size"
    arr = array.array("H", ids)  # uint16
    with open(DATA_BIN, "wb") as f:
        arr.tofile(f)
    ratio = len(text.encode("utf-8")) / len(ids)
    print(f"Wrote {DATA_BIN}: {len(ids):,} tokens "
          f"({os.path.getsize(DATA_BIN):,} bytes, {ratio:.2f} bytes/token)",
          file=sys.stderr)
    # Round-trip sanity check on the first chunk.
    vocab = build_vocab(merges)
    sample = decode(ids[:60], vocab)
    print("\n--- sanity: first 60 tokens decoded ---\n" + sample, file=sys.stderr)


def cmd_decode(args):
    obj, merges, ranks = load_vocab()
    vocab = build_vocab(merges)
    print(decode([int(x) for x in args.ids], vocab))


def main():
    ap = argparse.ArgumentParser(description="Byte-level BPE tokenizer (from scratch).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="Train BPE -> vocabulary.json")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("encode", help="Encode data.txt -> data.bin (uint16)")
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("decode", help="Decode token IDs -> text (sanity check)")
    p.add_argument("ids", nargs="+")
    p.set_defaults(func=cmd_decode)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
