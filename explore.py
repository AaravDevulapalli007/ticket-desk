from datasets import load_dataset

data = load_dataset("mteb/banking77")
print(data)

for row in data["train"].select(range(0,2000,200)):
    print(row["label_text"],"->", row["text"])