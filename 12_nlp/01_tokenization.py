from transformers import AutoTokenizer

tokenizer=AutoTokenizer.from_pretrained("bert-base-uncased")

texts = [
    "I love AI",
    "I love machine learning",
    "AI is useful"
]


encoded = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=10,
    return_tensors="pt"
)
print("inptut ids:")
print(encoded["input_ids"])

print("\nAttention Mask:")
print(encoded["attention_mask"])

print("\nShape:")
print(encoded["input_ids"].shape)
