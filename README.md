# Build an LLM from Scratch — Slack Knowledge Base Edition

**Status: complete.** All 6 roadmap stages — collect, tokenize, train,
generate, export, serve — are implemented and verified end-to-end, from a raw
Slack export through a model answering (well, *completing text* — see
below) inside a live Ollama instance. See
[Lessons Learned](#lessons-learned-theory--practice) for what building it
actually taught, versus what the theory promised going in.

An end-to-end, dependency-light pipeline that turns IDT Slack history into a
small GPT trained from scratch. The goal is to **learn the whole pipeline**
— data collection → tokenization → model → training → inference → export
→ serving — not to build a production model. (At ~1.6M training tokens, the
model learns *structure*, not *facts*; see
[Scale & expectations](#scale--expectations).)

```
slack_export.py ─► data.txt ─► tokenizer.py ─► vocabulary.json + data.bin ─► train_gpt.py ─► ckpt.pt ─► export_gguf.py ─► model.gguf ─► Ollama
   collect                       tokenize (BPE)                                 train / generate         GGUF export                    serve
```

## Pipeline at a glance

| Stage | Script | Input | Output | Deps |
|---|---|---|---|---|
| 1. Collect | `slack_export.py` | Slack API | `data.txt`, `parts/*.txt` | stdlib only |
| 2. Tokenize | `tokenizer.py` | `data.txt` | `vocabulary.json`, `data.bin` | stdlib only |
| 3. Train | `train_gpt.py train` | `data.bin` | `ckpt.pt` | torch, numpy |
| 4. Generate | `train_gpt.py generate` | `ckpt.pt` | text | torch, numpy |
| 5. Export | `export_gguf.py` | `ckpt.pt`, `vocabulary.json` | `model.gguf` | torch, numpy, gguf |
| 6. Serve | `ollama create`/`run` | `model.gguf`, `Modelfile` | chat/completion | Ollama |

Everything is orchestrated by the [`Makefile`](#makefile).

## Quickstart

```bash
# one-time: Python venv with PyTorch (CUDA) + numpy
make setup

# pull Slack history -> data.txt  (needs a token; skipped if data.txt exists)
export SLACK_TOKEN=xoxp-...
make corpus

# data.txt -> vocabulary.json + data.bin -> ckpt.pt
make all

# sample from the trained model
make generate
```

If `data.txt`, `vocabulary.json`, and `data.bin` already exist, jump straight to:

```bash
make setup && make train && make generate
```

## Stage 1 — Collect (`slack_export.py`)

Talks to the Slack Web API directly (no LLM involved). Reads channel history +
**every thread's replies**, resolves user IDs to names, strips Slack markup
(`<@U…|name>` → `@name`, `<url|label>` → `label`), drops join/leave/bot noise,
and writes one cleaned text file per channel plus a combined `data.txt`.

**Token:** create a Slack app at <https://api.slack.com/apps>, add User Token
scopes `channels:read`, `channels:history`, `users:read` (plus `groups:*` for
private channels), install it, and copy the `xoxp-…` token.

```bash
export SLACK_TOKEN=xoxp-...
python3 slack_export.py                      # all channels in CHANNELS dict
python3 slack_export.py --limit 500          # cap messages/channel
python3 slack_export.py --after 2024-01-01   # date cutoff (default: 36 months)
python3 slack_export.py --no-threads         # skip thread expansion (fast)
python3 slack_export.py --resume             # continue an interrupted long run
python3 slack_export.py C07N15F66TS          # specific channel IDs
```

Channels are listed in the `CHANNELS` dict at the top of the script — edit to
taste. Slack throttles aggressively; the script handles `429` with backoff, so
a full pull can take a while. For long runs use `nohup … &` and `--resume`.

## Stage 2 — Tokenize (`tokenizer.py`)

Byte-level **BPE built from scratch**: pre-tokenize into words with a regex,
start from a 256-byte alphabet, then iteratively merge the most frequent
adjacent token pair until the vocabulary reaches the target size.

```bash
python3 tokenizer.py train --vocab-size 8000   # data.txt -> vocabulary.json
python3 tokenizer.py encode                    # data.txt -> data.bin (uint16)
python3 tokenizer.py decode 256 257 2000       # sanity: IDs -> text
```

- `vocabulary.json` — `vocab_size`, the regex `pattern`, the ordered `merges`
  (enough to encode/decode), and a human-readable `vocab` map for inspection.
- `data.bin` — the corpus as a flat stream of `uint16` token IDs (the training
  data). 8000 < 65536, so `uint16` fits.

Training to 8000 tokens on a 5 MB corpus takes a few minutes (pure Python).

## Stage 3 & 4 — Train and generate (`train_gpt.py`)

A minimal GPT in PyTorch (~13.8M params at defaults, vocab_size=8000). Every roadmap component is
present and labelled: token + position **embeddings**, causal multi-head
**attention** (Q/K/V), **feed-forward** layers, an output head with
softmax-via-cross-entropy, and the **forward → loss → backprop → step** loop.
Uses CUDA automatically when available; saves the best-val-loss checkpoint.

```bash
python3 train_gpt.py train                                  # -> ckpt.pt
python3 train_gpt.py train --max-iters 3000 --dropout 0.2   # override any knob
python3 train_gpt.py generate --prompt "Hi @team-developer, " --max-new 300
```

Every hyperparameter in `DEFAULTS` is a CLI flag (`--block-size`, `--n-layer`,
`--n-head`, `--n-embd`, `--batch-size`, `--lr`, …). If you hit GPU OOM, lower
`--batch-size`.

## Stage 5 — Export to GGUF (`export_gguf.py`)

Our GPT (fused-QKV causal attention, GELU MLP, LayerNorm, tied embeddings) has
the exact same tensor shapes as GPT-2, so it maps directly onto GGUF's
built-in `gpt2` architecture — no custom inference code needed downstream.

```bash
python3 export_gguf.py                 # ckpt.pt + vocabulary.json -> model.gguf
python3 export_gguf.py --f16           # half the file size
```

The one nontrivial part is the tokenizer: `tokenizer.py`'s BPE merges raw
UTF-8 bytes, but GGUF's `gpt2` tokenizer type expects each vocab entry
pre-escaped through GPT-2's reversible byte↔unicode mapping (so unprintable
bytes stay valid strings in the vocab table) — `export_gguf.py` does that
re-encoding. It also selects `tokenizer.ggml.pre = "gpt-2"` (llama.cpp's
closest built-in pre-tokenizer regex to ours — not byte-identical on edge
cases like digit runs) and sets `bos`/`eos_token_id` to 0 as an inert
placeholder, since we never trained a real end-of-text token; bound
generation length with `num_predict` / `max_tokens` instead of relying on the
model to stop itself.

Verified correct: greedy decoding through `llama-cpp-python` against
`model.gguf` produces **byte-for-byte identical** output to greedy decoding
straight from `ckpt.pt` in PyTorch, for the same prompt.

## Stage 6 — Serve with Ollama

```bash
make ollama          # docker cp model.gguf + Modelfile into the container, ollama create + run
```

`Modelfile` uses `TEMPLATE "{{ .Prompt }}"` (raw passthrough, no chat
wrapping) since this is a completion model, not an instruction-tuned one.
`make ollama` assumes Ollama is reachable as a Docker container
(`OLLAMA_CONTAINER`, default `devops-agent-ollama-1`) rather than installed on
the host — adjust the variable, or drop the `docker cp`/`docker exec`
wrapping in the Makefile, if your setup differs.

## Makefile

| Target | Does |
|---|---|
| `make setup` | create `.venv`, install torch + numpy + gguf |
| `make corpus` | Slack → `data.txt` (needs `SLACK_TOKEN`; skipped if it exists) |
| `make tokenize` | `data.txt` → `vocabulary.json` + `data.bin` |
| `make train` | `data.bin` → `ckpt.pt` |
| `make generate` | sample from `ckpt.pt` |
| `make gguf` | `ckpt.pt` + `vocabulary.json` → `model.gguf` |
| `make ollama` | load `model.gguf` into the Ollama container and run it |
| `make all` | `tokenize` + `train` |
| `make clean` | remove `vocabulary.json`, `data.bin`, `ckpt.pt`, `model.gguf` |
| `make distclean` | also remove `.venv`, `parts/`, `data.txt` |

Override knobs inline:

```bash
make corpus   EXPORT_ARGS="--limit 0 --after 2024-01-01"
make tokenize VOCAB_SIZE=4000
make train    TRAIN_ARGS="--n-layer 8 --n-embd 512 --batch-size 16"
make generate GEN_ARGS='--prompt "" --max-new 400 --temperature 0.9'
make gguf     GGUF_ARGS="--f16"
make ollama   OLLAMA_CONTAINER=my-ollama OLLAMA_NAME=slack-gpt
```

`make` is dependency-aware: editing `data.txt` re-tokenizes; editing
`train_gpt.py` retrains; unchanged stages are skipped.

## Current corpus

| Artifact | Size | Notes |
|---|---|---|
| `data.txt` | 5.0 MB, ~65k lines | 10 channels, last 36 months, cleaned |
| `vocabulary.json` | 332 KB | 8,000 tokens (256 bytes + 7,744 merges) |
| `data.bin` | 3.2 MB | 1,634,053 `uint16` token IDs |

Channels: `k8s_onprem_support`, `team_developer`, `dtc_devops_crew`, `neteng`,
`sysops-support`, `team_admi`, `engineering`, `dtc-engineering`, `t_f5_for_k8s`,
`team_dtc_marcom`.

## Scale & expectations

1.6M tokens is *tiny* — real LLMs train on billions. Expect the model to learn
the **shape** of the data (channel headers, `[timestamp] author:` lines,
`@mentions`, Jira/ArgoCD URLs) while the content stays semantically nonsensical,
and expect **val loss to bottom out then rise** (overfitting) — the trainer
keeps the best checkpoint regardless. That's the correct outcome for a
learn-the-pipeline run. To go further: gather more data (wider date range / more
channels), then scale the model (`--n-layer`, `--n-embd`) and `--max-iters`.

## Lessons Learned: Theory ↔ Practice

CLAUDE.md (in this repo) is the theory reference this project was built
against. Here's where each concept actually landed in code, and what building
it — rather than just reading about it — surfaced that the theory alone
didn't:

| Theory (CLAUDE.md) | Practice (this repo) | What building it taught |
|---|---|---|
| Unicode / raw bytes | `tokenizer.py`'s `get_word_freqs` (UTF-8 bytes 0–255) | The alphabet really is "just numbers" — no character is special-cased, so Cyrillic in `#team_dtc_marcom` tokenizes the same way English does. |
| BPE tokenization | `tokenizer.py train`/`encode` | The vocabulary is a byte-compression artifact of *this* corpus — re-running `tokenizer.py train` on different data gives different token IDs for the same words. There's nothing universal about token 7825 meaning "Hi". |
| Embedding / Attention / Feed-Forward / Output | `train_gpt.py`'s `GPT`, `CausalSelfAttention`, `MLP` | The theory diagram (embed → attend → feed-forward → output) turned out to *be* the whole model — nothing else is needed to get coherent-looking text, at any scale. |
| Loss / Gradient / Backprop | `train_gpt.py`'s training loop | Watching val loss bottom out at iter 4500 then start rising (best val loss 3.7075) made "overfitting" concrete instead of abstract — the trainer's fix (keep the best checkpoint, not the last one) is a one-line consequence of that curve. |
| Parameters frozen at inference | `train_gpt.py generate` (`@torch.no_grad()`) | Same forward pass code as training, just without `loss.backward()` — inference isn't a different mode, it's training with the learning step removed. |
| GGUF / "export to Ollama format" | `export_gguf.py` | The roadmap's one-line "convert model.bin → GGUF" hid two real gotchas: our byte-level BPE had to be re-spelled through GPT-2's byte↔unicode escape table to be a legal GGUF vocab, and llama.cpp's pre-tokenizer registry key is `"gpt-2"` (hyphenated) — the unhyphenated `"gpt2"` fails to load with no hint as to why beyond "unknown pre-tokenizer type." |
| "3 things to query a model": vocab, weights, inference code | `model.gguf` + `Modelfile` + Ollama | GGUF collapses all three into one file plus a one-line template — the vocabulary.json / ckpt.pt split from training doesn't survive into serving. |

**The biggest lesson wasn't in the theory at all**: a model that talks *like*
your Slack history is not a model that can *answer questions about* your
Slack history. Nothing in stages 1–6 trains the model to do question
answering — it only ever learned "what token comes next in a Slack export."
Getting an actually useful assistant needs a different training objective
(instruction tuning / RLHF, per CLAUDE.md's Stage 4) and vastly more data,
which is deliberately out of scope here — see
[Scale & expectations](#scale--expectations). For actually asking an LLM
things, use one of the real pretrained models already available in the same
Ollama instance (`llama3.1:8b`, `qwen3:8b`, etc.) — this repo's model exists
to demonstrate *how the pipe is built*, not to compete with them.

## Files

```
slack_export.py    Stage 1: Slack -> data.txt
tokenizer.py       Stage 2: BPE train/encode/decode
train_gpt.py       Stage 3/4: GPT model + training + sampling
export_gguf.py     Stage 5: ckpt.pt + vocabulary.json -> model.gguf
Modelfile          Stage 6: Ollama model definition (FROM model.gguf)
Makefile           orchestration
parts/             per-channel exported text
data.txt           combined corpus
vocabulary.json    BPE vocabulary
data.bin           tokenized training stream (uint16)
ckpt.pt            trained model checkpoint
model.gguf         GGUF export of ckpt.pt, ready for llama.cpp/Ollama
```

## Notes

- `data.txt` and `parts/` contain real internal Slack messages — treat as
  confidential. Don't commit them, the trained checkpoint, or `model.gguf`
  to a public repo.
- The pipeline is intentionally dependency-light: stages 1–2 are pure stdlib;
  the model needs PyTorch; GGUF export additionally needs the `gguf` package.
