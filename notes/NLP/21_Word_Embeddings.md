# 21. Word Embeddings

## 1. Why do we need word embeddings?

Token IDs are numerical identifiers assigned to vocabulary entries.

For example:

| Word | Token ID |
|---|---:|
| Cat | 105 |
| Dog | 106 |
| Car | 900 |

Token IDs do not represent the meaning or similarity of words. Their numerical distances have no semantic meaning.

Word embeddings solve this problem by representing tokens as numerical vectors.

## 2. What are word embeddings?

A word embedding is a numerical vector representing a word or token in a multidimensional space.

Illustrative example:

| Word | Embedding |
|---|---|
| Cat | `[0.8, 0.6, 0.2]` |
| Dog | `[0.7, 0.7, 0.3]` |
| Car | `[-0.5, 0.2, 0.9]` |

These are example values, not actual pretrained embeddings.

Embeddings are learned numerical representations that can capture useful patterns involving:
- Word meaning and context.
- Relationships between words.
- Similarities between words.
- Syntactic patterns.

## 3. Embedding layer

An embedding layer works like a learnable lookup table.

It receives token IDs and retrieves their corresponding embedding vectors.

Example:

```text
Token ID 1 → [0.8, 0.3, 0.5]
Token ID 3 → [0.7, 0.2, 0.8]
Token ID 2 → [0.1, 0.9, 0.6]
```

The data flow is:

```text
Text
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Embedding Layer
  ↓
Embedding Vectors
  ↓
Further Model Layers
```

## 4. Embedding dimension

Embedding dimension is the number of numerical values in each embedding vector.

Example:

```python
[0.8, 0.3, 0.5]
```

Embedding dimension = 3.

If a model uses an embedding dimension of 768, each token is represented by a vector containing 768 values.

### Vocabulary size vs embedding dimension

- Vocabulary size = number of tokens.
- Embedding dimension = number of values representing each token.

For a vocabulary of 10,000 tokens and embedding dimension of 768:

```text
Embedding table shape = (10000, 768)
```

Number of embedding parameters:

```text
10000 × 768 = 7,680,000
```

## 5. How embeddings learn relationships

Models learn useful representations by observing patterns in training data.

Example:

```text
The cat drinks milk.
The dog drinks water.
The cat plays outside.
The dog plays outside.
```

Cat and dog appear in similar contexts. Training can therefore produce similar learned representations.

Words with similar learned representations may be close in vector space.

However, proximity does not mean two words have exactly the same meaning.

## 6. Cosine similarity

Cosine similarity measures the similarity in direction between two vectors.

Formula:

Cosine Similarity(A, B) = (A · B) / (||A|| × ||B||)

General interpretation:

| Value | Meaning |
|---:|---|
| Close to 1 | Similar vector directions |
| Close to 0 | Approximately perpendicular directions |
| Close to -1 | Opposite vector directions |

Cosine similarity is commonly used to compare word embeddings.

Important distinction:

- Training learns the embedding representations.
- Cosine similarity compares the resulting representations.

## 7. Static vs contextual embeddings

### Static embeddings

A word generally has one fixed vector regardless of the sentence.

Examples:
- Word2Vec
- GloVe
- FastText

### Contextual embeddings

A token's representation depends on surrounding context.

Example:

```text
I deposited money in the bank.
I sat beside the river bank.
```

The word bank has different meanings in these sentences.

Contextual models use surrounding words to build different representations.

Examples:
- BERT
- GPT

## 8. Word2Vec

Word2Vec is a method for learning word embeddings from large text collections.

Its central idea:

Words appearing in similar contexts tend to develop similar learned representations.

It has two main architectures.

### A. CBOW — Continuous Bag of Words

CBOW predicts a target word using surrounding context words.

Example:

```text
I love ___ learning
```

Input:
- I
- love
- learning

Target:
- machine

Relationship:

```text
Context → Target Word
```

### B. Skip-gram

Skip-gram predicts surrounding context words using the target word.

Example:

```text
I love machine learning
```

Target:
- machine

Predicted context:
- I
- love
- learning

Relationship:

```text
Target Word → Context
```

### CBOW vs Skip-gram

| Feature | CBOW | Skip-gram |
|---|---|---|
| Input | Context words | Target word |
| Prediction | Target word | Context words |
| Direction | Context → Target | Target → Context |

## 9. How Word2Vec learns embeddings

Word2Vec starts with initialized embedding parameters.

Training process:

1. Receive input words.
2. Look up their embedding vectors.
3. Predict the target or surrounding words.
4. Calculate prediction loss.
5. Use backpropagation to calculate gradients.
6. Update trainable parameters using gradient-based optimization.

This process repeats across many training examples.

The vectors become useful representations as training progresses.

Important: The objective is to reduce prediction loss, not simply to move one embedding geometrically closer to another.

## 10. Negative Sampling

Negative sampling is a training technique used to make Word2Vec more computationally efficient.

Instead of calculating probabilities over the entire vocabulary for every training example, it trains the model to distinguish genuine word-context pairs from randomly sampled negative pairs.

Example:

Positive pair:
```text
(dog, bark)
```

Negative pair:
```text
(dog, car)
```

The model learns to assign higher scores to genuine pairs than to sampled negative pairs.

## 11. Hierarchical Softmax

Hierarchical Softmax is another technique for efficient word prediction.

It uses a binary tree structure to calculate word probabilities without computing a full probability distribution over the entire vocabulary in the usual way.

## 12. Word2Vec practical implementation using Gensim

Install:

```bash
pip install gensim
```

Import:

```python
from gensim.models import Word2Vec
```

Prepare tokenized sentences:

```python
sentences = [
    ["the", "cat", "drinks", "milk"],
    ["the", "dog", "drinks", "water"],
    ["the", "cat", "plays", "outside"],
    ["the", "dog", "plays", "outside"],
    ["machine", "learning", "is", "useful"],
    ["deep", "learning", "uses", "neural", "networks"]
]
```

Each inner list represents one tokenized sentence.

Create and train the model:

```python
model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=2,
    min_count=1,
    sg=1,
    epochs=100
)
```

### Important parameters

| Parameter | Meaning |
|---|---|
| `sentences` | Tokenized training sentences |
| `vector_size` | Number of dimensions in each embedding |
| `window` | Maximum context distance |
| `min_count` | Minimum word frequency for vocabulary inclusion |
| `sg=0` | CBOW |
| `sg=1` | Skip-gram |
| `epochs` | Number of training passes |

The 100 epochs above are for a tiny demonstration dataset, not a universal recommendation.

### Inspect vocabulary

```python
print(model.wv.index_to_key)
```

`model.wv` provides access to learned word vectors.

`index_to_key` returns the vocabulary words.

### Retrieve a word embedding

```python
vector = model.wv["cat"]

print(vector)
print(vector.shape)
```

With `vector_size=100`, the output shape is:

```text
(100,)
```

### Find similar words

```python
similar_words = model.wv.most_similar("cat")

print(similar_words)
```

This returns words ranked by cosine similarity.

A tiny training dataset may produce unreliable results. Real-world embeddings require much larger and more representative corpora.

## 13. Limitations of Word2Vec

1. Static embeddings: one fixed vector per word.
2. Out-of-vocabulary problem: basic Word2Vec cannot retrieve an embedding for a word absent from its vocabulary.
3. Limited context: it learns from local context windows and does not directly model long-range sentence relationships.

## 14. GloVe — Global Vectors for Word Representation

GloVe is an embedding method developed at Stanford.

It learns embeddings using global word co-occurrence statistics.

Co-occurrence means how frequently two words appear together within a specified context window across a text corpus.

Conceptual process:

```text
Large Text Collection
       ↓
Word Co-occurrence Statistics
       ↓
GloVe Training
       ↓
Learned Word Embeddings
```

### Word2Vec vs GloVe

| Feature | Word2Vec | GloVe |
|---|---|---|
| Main approach | Predict target or context words | Global co-occurrence statistics |
| Training information | Local context windows | Global co-occurrence information |
| Output | Static embeddings | Static embeddings |

## 15. FastText

FastText was developed by Facebook AI Research.

It represents words using character n-grams.

An n-gram is a sequence of n consecutive elements.

FastText uses character n-grams.

Example:

```text
playing
```

Illustrative character trigrams:

```text
pla
lay
ayi
yin
ing
```

FastText learns representations for subword pieces and combines them to construct word representations.

### Why FastText is useful

It can better handle:
- Rare words.
- Morphologically related words.
- Words sharing prefixes and suffixes.
- Some unseen words.

It can construct a representation for an unseen word when its character n-grams are available in the learned subword vocabulary.

### Word2Vec vs GloVe vs FastText

| Feature | Word2Vec | GloVe | FastText |
|---|---|---|---|
| Main idea | Word prediction | Global co-occurrence | Character n-grams |
| Uses subwords | No | No | Yes |
| Handles rare words | Limited | Limited | Better |
| Static embeddings | Yes | Yes | Yes |

## 16. Key takeaways

1. Token IDs are identifiers, not semantic representations.
2. Embeddings represent tokens as numerical vectors.
3. An embedding layer retrieves vectors using token IDs.
4. Embedding dimension determines the number of values per vector.
5. Training helps embeddings capture useful relationships.
6. Cosine similarity compares vector directions.
7. Word2Vec has CBOW and Skip-gram architectures.
8. CBOW predicts a target from context.
9. Skip-gram predicts context from a target.
10. Negative sampling helps make Word2Vec training efficient.
11. GloVe learns from global co-occurrence statistics.
12. FastText uses character n-grams.
13. Word2Vec, GloVe, and FastText produce static embeddings.
14. Contextual models such as BERT and GPT produce context-dependent representations.