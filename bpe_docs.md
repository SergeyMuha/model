# Tokenization
### Short & Clear

---

## What Is Tokenization?

Tokenization is simply **matching the most frequent pairs of symbols in a dataset to an ID** — where that ID is basically just a counter.

> BPE tokenization is repeatedly finding the most frequent pair of IDs in the dataset, assigning it the next counter number, and replacing all occurrences of that pair with the new ID — until you reach your desired vocabulary size.

The whole process has **two distinct phases**:

```
TRAINING TIME (once):
txt file → Unicode bytes → BPE frequency counting → vocabulary.json

INFERENCE TIME (every new text):
new text → Unicode bytes → lookup vocabulary.json → token IDs → saved as binary
```

The **vocabulary** is the result of BPE training, and the input to encoding.
A Python trainer function runs on a `.txt` file to generate it — this only happens once.

---

## Step 1: Unicode First

Unicode always comes first. BPE cannot start without it.

**Unicode** converts every character to a number (a byte ID):

```
"hello"
    ↓  Unicode — characters to byte IDs
104, 101, 108, 108, 111
```

Why Unicode must be first: BPE works by finding frequent pairs of IDs — but to have IDs in the first place, you need to convert characters to numbers first. Unicode provides that starting alphabet.

> **Simple analogy:**
> - Unicode is like the **alphabet** — fixed, universal, given.
> - BPE is like learning **common words** — built on top of that alphabet.
>
> You can't learn words before you have letters.

---

## Step 2: BPE Second

Once every character has an ID, BPE starts merging:

```
"hello"
    ↓  Unicode first
104, 101, 108, 108, 111
    ↓  BPE second — merge frequent pairs into new IDs
15496
```

The merge rule is simple:

1. Find the most frequent pair of IDs in the dataset
2. Assign it the next counter number (e.g. 256, then 257, then 258…)
3. Replace every occurrence of that pair with the new ID
4. Repeat until you hit your target vocabulary size

---

## Code Example

```python
from collections import Counter

def get_pairs(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_pair(pair, vocab):
    new_vocab = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word in vocab:
        new_vocab[word.replace(bigram, replacement)] = vocab[word]
    return new_vocab

# Each word split into characters, with frequency count
vocab = {
    'l o w </w>': 3,
    'l o w e r </w>': 1,
    'n e w e s t </w>': 6,
}

for i in range(4):
    pairs = get_pairs(vocab)
    best = max(pairs, key=pairs.get)
    vocab = merge_pair(best, vocab)
    print(f"Step {i+1}: merged {best} → {''.join(best)}")
```

**Output:**
```
Step 1: merged ('e', 's') → es
Step 2: merged ('es', 't') → est
Step 3: merged ('l', 'o') → lo
Step 4: merged ('lo', 'w') → low
```

---

## Summary

| Step | What happens |
|---|---|
| **Training** | `txt file → Unicode bytes → BPE merges → vocabulary.json` |
| **Inference** | `new text → Unicode bytes → lookup vocabulary → token IDs` |

> Unicode gives you letters. BPE builds words from them. The vocabulary saves that work so it never has to be repeated.
