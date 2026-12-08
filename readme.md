# Byte-Level BPE Tokenizer from Scratch

A small, readable implementation of the tokenizer idea behind GPT-style language models, written in plain Python to understand how text becomes numbers. Built for learning

## The idea

Neural networks can't read letters, only numbers. A tokenizer converts text into a list of integers (token IDs) and back. This does it following steps:

**1. Start from bytes.** Text is converted to UTF-8 bytes, which are numbers from 0 to 255. So the tokenizer begins with 256 base tokens and can represent any text, including emoji and Hindi, without ever hitting an "unknown" token.

**2. Split into chunks.** A regex (the GPT-2 pattern) cuts the text into words, numbers and punctuation, keeping the space attached to the front of a word:

```
"the cat sat."  ->  ["the", " cat", " sat", "."]
```

Merges only happen inside a chunk, so tokens never span two words.

**3. Learn merges (training).** Count how often each neighbouring pair of bytes appears across all chunks give the most frequent pair a new token ID (starting at 256) and replace it everywhere. Repeat until the vocabulary reaches the size you chose.

```
(116, 104) -> 256     # "t" + "h"  = "th"
(256, 101) -> 257     # "th" + "e" = "the"
```

The list of learned rules (`merges`) is the trained tokenizer. A second table, `vocab`, maps each token ID back to the bytes it stands for.

**4. Encode and decode.**
- `encode(text)`: split into chunks, convert to bytes, apply the merges in the order they were learned. Returns a list of token IDs.
- `decode(ids)`: look up each ID in `vocab`, join the bytes and convert them back to text.

```
text --encode--> [token IDs] --decode--> same text
```

## How to run

```bash
git clone https://github.com/Manasoak/Tokenizer
cd Tokenizer
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The tokenizer was trained on *The Adventures of Sherlock Holmes* from [Project Gutenberg](https://www.gutenberg.org). Download it as "Plain Text UTF-8" (or use any plain-text file) and save it as `data/train.txt`.

Train and print every learned token:

```bash
python tokenizer.py
```

Use it in your own code:

```python
from tokenizer import train, build_vocab, encode, decode

text = open("data/train.txt", encoding="utf-8").read()
merges, ratio = train(text, 500)       # vocab size 500
vocab = build_vocab(merges)

ids = encode("the cat sat.", merges)
print(ids)
print(decode(ids, vocab))              # the cat sat.
```

## Notes

- **Vocab size** can be any number from 256 upward. Larger gives better compression but slower training.
- **Compression ratio** is `bytes before / tokens after`. Higher means shorter sequences.
- Training is simple and not optimized, so use a small text (a few hundred KB) for quick runs.

### Vocab size vs compression ratio

Results on *The Adventures of Sherlock Holmes*:

| Vocab size | Merges learned | Training time | Compression ratio |
|---|---|---|---|
| 300 | 44 | 8.7s | 1.46 |
| 500 | 244 | 36.0s | 2.12 |
| 1000 | 744 | 92.2s | 2.68 |

## What's not included

Special tokens (such as `<|endoftext|>`), saving and loading merges, and a speed-optimized version.
