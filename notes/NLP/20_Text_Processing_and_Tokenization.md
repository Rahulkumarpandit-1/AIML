# 20. Text Processing and Tokenization

## 1. Why text processing is needed

Machine learning models work with numerical representations. Human language is text, so raw text must be converted into numerical data before it can be processed by a model.

The general process is:

**Raw text → Preprocessing → Tokenization → Token IDs → Model**

## 2. Text preprocessing

Text preprocessing prepares raw text for further processing.

Common operations include:

- Removing unnecessary whitespace.
- Converting text to lowercase when appropriate.
- Removing unwanted characters when they are not useful.
- Handling missing or invalid text.
- Removing duplicate records when appropriate.

Example:

```python
text = "  HELLO World!  "

clean_text = text.strip().lower()

print(clean_text)
```

Output:

```text
hello world!
```

Important: Do not remove information blindly. Punctuation, capitalization, and other details can carry meaning.

## 3. Tokenization

Tokenization is the process of splitting text into smaller units called tokens.

Tokens can be:

- Words
- Subwords
- Characters
- Punctuation
- Special tokens

Example:

```text
"I love machine learning"
```

A word-level tokenizer might produce:

```text
["I", "love", "machine", "learning"]
```

The exact tokens depend on the tokenizer being used.

## 4. Vocabulary and token IDs

A vocabulary is the collection of tokens known to a tokenizer.

Each vocabulary token has a unique numerical ID.

Example:

| Token | Token ID |
|---|---:|
| I | 10 |
| love | 25 |
| machine | 42 |
| learning | 57 |

These IDs are illustrative; actual IDs depend on the tokenizer.

Important points:

- A token ID identifies a vocabulary entry.
- Token IDs are not meaningful numerical measurements.
- A larger token ID does not mean a token is more important.
- The model uses these IDs to look up learned embedding vectors.

## 5. Out-of-vocabulary (OOV) problem

An out-of-vocabulary token is a token that is not present in the tokenizer's vocabulary.

Word-level tokenization can struggle with:

- Rare words.
- New words.
- Different word forms.
- Spelling variations.

A tokenizer may use an unknown token such as `[UNK]` when it cannot represent a word.

## 6. Subword tokenization

Subword tokenization divides words into smaller reusable pieces.

Example:

```text
learning → learn + ing
learned  → learn + ed
```

The actual split depends on the tokenizer and its vocabulary. Subword pieces are not always identical to linguistic word roots or suffixes.

Benefits:

- Handles many unfamiliar words.
- Reuses common word pieces.
- Reduces the need for a separate vocabulary entry for every complete word.
- Helps represent rare words.

### Common tokenization algorithms

| Algorithm | Common association |
|---|---|
| BPE | GPT-style tokenizers |
| WordPiece | BERT |
| SentencePiece | Used by models such as T5 and some LLaMA implementations |

These are high-level associations. Different models may use different tokenizer configurations.

## 7. Special tokens

Special tokens provide structural information to a model.

| Token | Purpose |
|---|---|
| `[UNK]` | Represents an unknown token |
| `[PAD]` | Fills unused sequence positions |
| `[BOS]` | Marks the beginning of a sequence |
| `[EOS]` | Marks the end of a sequence |
| `[CLS]` | Special classification token used by models such as BERT |
| `[SEP]` | Separates sequences or marks a sequence boundary in BERT |

Example:

```text
[CLS] I love machine learning [SEP]
```

Special token spellings and usage vary by model.

## 8. Padding

Padding adds special padding tokens to shorter sequences so that sequences in a batch have compatible lengths.

Example:

```text
Sentence 1: [I, love, NLP]
Sentence 2: [I, love, machine, learning, NLP]
```

After padding to length five:

```text
Sentence 1: [I, love, NLP, PAD, PAD]
Sentence 2: [I, love, machine, learning, NLP]
```

Padding allows sequences of different lengths to be processed together in a batch.

## 9. Truncation

Truncation removes tokens when a sequence exceeds the permitted maximum length.

Example:

```text
Original:
[I, love, machine, learning, and, artificial, intelligence]

After truncation:
[I, love, machine, learning, and]
```

Truncation does not summarize text. It removes excess tokens.

**Important:** `max_length` includes special tokens added by the tokenizer.

## 10. Attention mask

An attention mask identifies which token positions are actual sequence tokens and which are padding positions.

Typical convention:

- `1` = actual token position.
- `0` = padding position.

Example:

```text
Input IDs:     [101, 1045, 2293, 102, 0, 0]
Attention Mask:[  1,    1,    1,   1, 0, 0]
```

Here, the last two positions are padding positions.

The attention mask helps the model distinguish padding from actual tokens.

## 11. Hugging Face tokenizer

Install Transformers:

```bash
pip install transformers
```

Load a pretrained tokenizer:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)
```

Tokenize text:

```python
text = "I love machine learning"

tokens = tokenizer.tokenize(text)

print(tokens)
```

Convert tokens into IDs:

```python
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print(token_ids)
```

The tokenizer assigns IDs according to its vocabulary.

## 12. Encoding text

The tokenizer can perform tokenization, add required special tokens, and generate numerical IDs in one operation.

```python
encoded = tokenizer(text)

print(encoded)
```

Typical output fields include:

- `input_ids`: numerical token IDs.
- `token_type_ids`: identifies which input sequence a token belongs to; commonly used by BERT-style models.
- `attention_mask`: identifies actual token positions versus padding positions.

For a single input sequence, BERT's `token_type_ids` are generally all zero.

## 13. Batch tokenization

Multiple sentences can be tokenized together:

```python
texts = [
    "I love artificial intelligence",
    "Machine learning is useful",
    "I am learning NLP"
]

encoded = tokenizer(
    texts,
    padding=True,
    truncation=True
)
```

### Important padding options

| Setting | Meaning |
|---|---|
| `padding=True` | Pads sequences to the longest sequence in the batch |
| `padding="max_length"` | Pads every sequence to the specified maximum length |
| `truncation=True` | Removes tokens exceeding the maximum length |
| `max_length=10` | Sets the maximum total sequence length, including special tokens |

To pad every sequence to exactly ten positions:

```python
encoded = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=10
)
```

## 14. Returning PyTorch tensors

Use `return_tensors="pt"` to return PyTorch tensors:

```python
encoded = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="pt"
)
```

The `"pt"` stands for PyTorch.

The shape of `input_ids` is:

```text
(batch_size, sequence_length)
```

For three sentences padded to ten positions:

```text
torch.Size([3, 10])
```

This means three sequences, each containing ten token positions.

## 15. Token IDs versus embeddings

These are two different things.

**Token IDs:**
- Integer identifiers for vocabulary entries.
- Example: `[101, 1045, 2293, 102]`.
- They identify tokens.

**Embeddings:**
- Learned numerical vectors associated with tokens.
- They provide representations that a model can use.
- The model uses token IDs to look up embedding vectors.

Conceptual flow:

```text
Text
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Embedding layer
  ↓
Embedding vectors
  ↓
Model layers
```

Do not confuse token IDs with embeddings.

## 16. Complete practical example

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

texts = [
    "I love artificial intelligence",
    "Machine learning is useful",
    "I am learning NLP"
]

encoded = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=10,
    return_tensors="pt"
)

print("Input IDs:")
print(encoded["input_ids"])

print("\\nAttention Mask:")
print(encoded["attention_mask"])

print("\\nShape:")
print(encoded["input_ids"].shape)
```

## 17. Key takeaways

1. Preprocessing prepares raw text.
2. Tokenization splits text into tokens.
3. Vocabulary stores known tokens.
4. Token IDs identify vocabulary entries.
5. Subword tokenization helps handle rare and unfamiliar words.
6. Special tokens provide structural information.
7. Padding fills shorter sequences.
8. Truncation removes excess tokens.
9. Attention masks distinguish actual tokens from padding.
10. `return_tensors="pt"` returns PyTorch tensors.
11. Token IDs are not embeddings.
12. `max_length` includes special tokens.