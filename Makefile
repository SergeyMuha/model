# Makefile — Slack knowledge base -> BPE corpus -> minimal GPT
#
#   make setup      create .venv and install torch + numpy (one time)
#   make corpus     pull Slack history -> data.txt          (needs SLACK_TOKEN)
#   make tokenize   data.txt -> vocabulary.json + data.bin
#   make train      data.bin -> ckpt.pt
#   make generate   sample text from the trained model
#   make all        tokenize + train (assumes data.txt already exists)
#   make clean      remove generated artifacts
#
# Override knobs on the command line, e.g.:
#   make corpus   EXPORT_ARGS="--limit 0 --after 2024-01-01"
#   make tokenize VOCAB_SIZE=4000
#   make train    TRAIN_ARGS="--n-layer 8 --n-embd 512 --batch-size 16"
#   make generate GEN_ARGS='--prompt "Hi @team-developer, " --max-new 400'

PY               ?= python3
VENV             := .venv
VENV_PY          := $(VENV)/bin/python
VOCAB_SIZE       ?= 8000
EXPORT_ARGS      ?= --limit 0
TRAIN_ARGS       ?=
GEN_ARGS         ?= --prompt "Hi @team-developer, " --max-new 300
GGUF_ARGS        ?=
OLLAMA_CONTAINER ?= devops-agent-ollama-1
OLLAMA_NAME      ?= slack-gpt

.DEFAULT_GOAL := help
.PHONY: help setup corpus tokenize train generate gguf ollama all clean distclean

help:
	@echo "make setup     - create .venv + install torch, numpy, gguf"
	@echo "make corpus    - Slack -> data.txt        (needs SLACK_TOKEN)"
	@echo "make tokenize  - data.txt -> vocabulary.json + data.bin"
	@echo "make train     - data.bin -> ckpt.pt"
	@echo "make generate  - sample from ckpt.pt"
	@echo "make gguf      - ckpt.pt + vocabulary.json -> model.gguf"
	@echo "make ollama    - load model.gguf into the Ollama container and run it"
	@echo "make all       - tokenize + train"
	@echo "make clean     - remove vocabulary.json, data.bin, ckpt.pt, model.gguf"
	@echo ""
	@echo "vars: VOCAB_SIZE=$(VOCAB_SIZE)  EXPORT_ARGS='$(EXPORT_ARGS)'  TRAIN_ARGS='$(TRAIN_ARGS)'"
	@echo "      OLLAMA_CONTAINER=$(OLLAMA_CONTAINER)  OLLAMA_NAME=$(OLLAMA_NAME)"

# --- 0. environment (only the model step needs torch/numpy) ----------------
setup: $(VENV)/.stamp
$(VENV)/.stamp:
	$(PY) -m venv $(VENV)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install torch numpy gguf
	@touch $@

# --- 1. data collection (stdlib only) --------------------------------------
# Only runs if data.txt is missing; `rm data.txt` (or run slack_export.py
# directly) to force a fresh pull.
corpus: data.txt
data.txt:
	@test -n "$$SLACK_TOKEN" || { echo "ERROR: export SLACK_TOKEN=xoxp-... first"; exit 1; }
	$(PY) slack_export.py $(EXPORT_ARGS)

# --- 2. tokenization (stdlib only) -----------------------------------------
tokenize: data.bin
vocabulary.json: data.txt tokenizer.py
	$(PY) tokenizer.py train --vocab-size $(VOCAB_SIZE)
data.bin: vocabulary.json
	$(PY) tokenizer.py encode

# --- 3. training (always runs — `train` is an action, not a cached file) ---
# Prereqs are built if missing, then training runs every time you invoke it.
train: data.bin $(VENV)/.stamp
	$(VENV_PY) train_gpt.py train $(TRAIN_ARGS)

# --- 4. inference ----------------------------------------------------------
generate: $(VENV)/.stamp
	@test -f ckpt.pt || { echo "ERROR: no ckpt.pt yet — run 'make train' first"; exit 1; }
	$(VENV_PY) train_gpt.py generate $(GEN_ARGS)

# --- 5. export to GGUF ------------------------------------------------------
# ckpt.pt is architecturally GPT-2-shaped, so it maps directly onto GGUF's
# built-in "gpt2" arch — see export_gguf.py for the tensor/tokenizer mapping.
gguf: model.gguf
model.gguf: ckpt.pt vocabulary.json export_gguf.py
	$(VENV_PY) export_gguf.py $(GGUF_ARGS)

# --- 6. load into Ollama ----------------------------------------------------
# Ollama here runs inside the pre-existing $(OLLAMA_CONTAINER) container, not
# on the host — no local `ollama` CLI needed. Adjust OLLAMA_CONTAINER if your
# Ollama lives elsewhere (or on the host, drop the docker cp/exec wrapping).
ollama: model.gguf
	docker cp model.gguf $(OLLAMA_CONTAINER):/tmp/model.gguf
	docker cp Modelfile $(OLLAMA_CONTAINER):/tmp/Modelfile
	docker exec $(OLLAMA_CONTAINER) ollama create $(OLLAMA_NAME) -f /tmp/Modelfile
	docker exec -it $(OLLAMA_CONTAINER) ollama run $(OLLAMA_NAME)

all: tokenize train

clean:
	rm -f vocabulary.json data.bin ckpt.pt model.gguf

distclean: clean
	rm -rf $(VENV) parts data.txt
