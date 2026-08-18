# CLAUDE.md — Build LLM from Scratch Project

This file summarizes the concepts and roadmap discussed in our session.
Use it as a reference while building your LLM.

---

## Mental Model: What is an LLM?

A model is a file containing billions of numbers (parameters) learned during training.
It takes token IDs as input and predicts the next token as output.
It does not learn during inference — parameters are frozen after training.

---

## Stage 1: Data Collection & Preparation

### Pipeline

```
dataset.txt
    ↓  Unicode (global standard — each character → number)
raw bytes: h=104, e=101, l=108, l=108, o=111
    ↓  BPE training (frequency counting on full dataset)
vocabulary.json
    ↓  BPE encoding (lookup vocabulary on same dataset)
data.bin
```
make
### Unicode
- Every character has a universal numeric code (ASCII/Unicode)
- Global standard — same on every computer
- This is the entry point before any AI processing

### BPE Tokenization (Byte Pair Encoding)
- Starts from raw Unicode byte values (0–255)
- Repeatedly finds the most frequent pair of IDs in the dataset
- Assigns that pair the next available counter ID (starting at 256)
- Replaces all occurrences of that pair with the new ID
- Repeats until vocabulary size is reached (typically 32k–100k tokens)
- The resulting ID for any word is arbitrary — just a counter value
- Same word gets different IDs in different tokenizers (GPT-2, GPT-4, LLaMA all differ)

### Tokenizer: Two Separate Steps

**Step 1 — Build vocabulary (runs once on dataset):**
```
dataset.txt → frequency counting → vocabulary.json
```

**Step 2 — Encode dataset (runs once, uses vocabulary):**
```
dataset.txt + vocabulary.json → token IDs → data.bin
```

### Storage Formats
- Raw data: `.txt`, `.jsonl`, `.warc` files
- After tokenization: `.bin` or `.npy` binary files
- Binary stores the raw number in bits (2 bytes per uint16 token) — not human-readable text
- Much more compact and faster to read than text during training

### Key Files Produced
| File | Contents | Purpose |
|---|---|---|
| `vocabulary.json` | token → ID lookup table | translate text to numbers |
| `data.bin` | stream of uint16 token IDs | actual training data fed to model |

---

## Stage 2: Model Architecture (Transformer)

The model receives token IDs and predicts the next token ID.

```
token IDs
    ↓  Embedding layer       — convert IDs to vectors (lists of numbers)
    ↓  Attention mechanism   — gather context from other tokens
    ↓  Feed Forward layers   — process and store knowledge
    ↓  Output layer          — convert to probabilities over vocabulary
predicted next token
```

### Component 1: Embedding Layer
- Converts each token ID into a vector (list of hundreds of numbers)
- Similar words get similar vectors
- One number cannot capture meaning — a vector encodes many dimensions

### Component 2: Attention Mechanism
- Allows every token to look at all other tokens
- Assigns attention scores: how relevant is each token to understanding me?
- Uses Query (what am I looking for?), Key (what do I contain?), Value (what do I give?)
- Same word gets different meaning depending on context ("bank" near "river" vs "loan")

### Component 3: Feed Forward Layers
- Processes each token individually after attention
- Stores factual knowledge
- Applies mathematical transformations to the vectors

### Component 4: Output Layer
- Converts final vector into probabilities for every token in vocabulary
- Uses Softmax: raw numbers → probabilities that sum to 100%
- Highest probability token is selected as prediction

### Where vocabulary.json and data.bin are used

```
vocabulary.json
    ↓  (converts text to IDs before entering model — used at the door)
data.bin
    ↓  (feeds chunks of token IDs into the model during training)
Embedding → Attention → Feed Forward → Output
```

---

## Stage 3: Training

The model learns by adjusting its parameters to predict the next token correctly.

### Parameters
- All the numbers inside the model layers (embeddings, Q/K/V weights, feed forward weights)
- Billions of them
- Training finds the right values for all of them

### Training Loop (repeats billions of times)

```
chunk from data.bin
    ↓  Forward Pass — run through all layers → predicted token
    ↓  Loss calculation — how wrong was the prediction? (single number)
    ↓  Backward Pass (Backpropagation) — which parameters caused the error?
    ↓  Gradient Descent — update every parameter by a small amount
repeat
```

### Key Concepts
- **Loss**: measures how wrong the model was — lower is better
- **Gradient**: tells each parameter "increase or decrease, by this much"
- **Learning rate**: small number (e.g. 0.0001) controlling step size — too large = overcorrects, too small = too slow
- **Backpropagation**: walks backwards through layers assigning blame scores to each parameter
- **Forward pass only** during inference (querying) — no parameter updates

---

## Stage 4: Evaluation & Alignment

### Evaluation
- Test on held-out data the model never saw during training
- Metrics: Perplexity (lower = better), benchmarks (math, reasoning, coding), human ratings
- If results are poor → fix training data, architecture, or parameters

### Alignment (RLHF)
A trained model predicts tokens but is not automatically helpful or safe.
RLHF (Reinforcement Learning from Human Feedback) fixes this:

```
1. Show humans multiple model responses to same prompt
2. Humans rank which response is better
3. Train a reward model to predict human preferences
4. Use reward model to further train LLM toward preferred responses
```

---

## From Training to Querying

After training, parameters are saved:
```
training finishes → model.bin (gigabytes to terabytes)
```

To query the model you need 3 things:
```
vocabulary.json   — convert your text to token IDs
model.bin         — trained parameters
inference code    — software that runs input through the layers
```

Query flow:
```
you type: "what is the capital of France?"
    ↓  vocabulary.json
token IDs
    ↓  forward pass through model.bin layers
    ↓  output layer → probabilities
predicted token: "Paris"
    ↓  vocabulary.json (reversed)
you see: "Paris"
```

---

## Build Roadmap (nanoGPT on NVIDIA GPU)

Using [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy.

```
STEP 1: Set up environment
        Python + PyTorch + CUDA

STEP 2: Prepare training data
        download text dataset → tokenize → data.bin + vocabulary.json

STEP 3: Build the model
        implement Transformer architecture in Python

STEP 4: Train the model
        run training loop on GPU

STEP 5: Export to Ollama format
        convert model.bin → GGUF format → load into Ollama

STEP 6: Query it
        ollama run mymodel "your question here"
```

---

## Key Terms Glossary

| Term | Definition |
|---|---|
| Token | a chunk of text (word, subword, or character) represented as an ID |
| Vocabulary | lookup table mapping tokens to IDs |
| BPE | algorithm that builds vocabulary by merging frequent pairs |
| Parameter | a number inside the model that gets adjusted during training |
| Embedding | converting a token ID into a vector of numbers |
| Attention | mechanism allowing tokens to look at each other for context |
| Loss | measure of how wrong the model's prediction was |
| Gradient | direction and size of adjustment needed for each parameter |
| Backpropagation | algorithm that calculates gradients by walking backwards through layers |
| Inference | running the model to get a prediction (no parameter updates) |
| RLHF | technique to align model behavior with human preferences |
| GGUF | file format used by Ollama to run models |
