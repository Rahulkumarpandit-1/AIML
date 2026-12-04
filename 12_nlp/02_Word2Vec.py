from gensim.models import Word2Vec

sentences = [
    ["the", "cat", "drinks", "milk"],
    ["the", "dog", "drinks", "water"],
    ["the", "cat", "plays", "outside"],
    ["the", "dog", "plays", "outside"],
    ["machine", "learning", "is", "useful"],
    ["deep", "learning", "uses", "neural", "networks"]
]

model=Word2Vec(
    sentences=sentences,
    sg=1,
    vector_size=100,
    window=2,
    min_count=1,
    epochs=100
)
vector=model.wv["cat"]

similar_words=model.wv.most_similar("cat")
print("\n Words simliar to cat")
print(similar_words)

print("\n Embedding of cat:")
print("\n Embedding shape:")

print(vector.shape)

print("Vocabulary:")
print(model.wv.index_to_key)