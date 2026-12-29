import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

import torch  # keep torch before faiss
import faiss
import numpy as np
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

faiss.omp_set_num_threads(1)

tokenizer = AutoTokenizer.from_pretrained("model")
model = AutoModel.from_pretrained("model").eval()

def embed(texts, batch_size=64):
    """Turn sentences into lists of numbers that capture their meaning."""
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], padding=True,
                        truncation=True, return_tensors="pt")
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        vec = (hidden * mask).sum(1) / mask.sum(1)      # average over words
        vec = torch.nn.functional.normalize(vec, dim=-1)
        out.append(vec.numpy())
    return np.vstack(out).astype("float32")

def build_index():
    train = load_dataset("mteb/banking77")["train"]
    texts = list(train["text"])
    intents = list(train["label_text"])
    vectors = embed(texts)
    index = faiss.IndexFlatIP(vectors.shape[1])         # similarity search
    index.add(vectors)
    faiss.write_index(index, "index.faiss")
    with open("index_meta.json", "w") as f:
        json.dump({"texts": texts, "intents": intents}, f)
    print("Index built with", index.ntotal, "messages")

if not os.path.exists("index.faiss"):
    build_index()

index = faiss.read_index("index.faiss")
meta = json.load(open("index_meta.json"))

def similar(text, k=3):
    scores, ids = index.search(embed([text]), k)
    return [{"message": meta["texts"][i], "intent": meta["intents"][i],
             "similarity": round(float(s), 3)}
            for s, i in zip(scores[0], ids[0])]

if __name__ == "__main__":
    for q in ["My card has not arrived yet", "I was charged twice for my coffee"]:
        print("\nQuery:", q)
        for r in similar(q):
            print("  ", r)