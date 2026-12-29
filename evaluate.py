import numpy as np
import torch
from collections import Counter
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("model")
model = AutoModelForSequenceClassification.from_pretrained("model").eval()
id2label = model.config.id2label
test = load_dataset("mteb/banking77")["test"]


probs = []
with torch.no_grad():
    for i in range(0, len(test), 64):
        texts = test[i:i + 64]["text"]
        enc = tok(texts, padding=True, truncation=True, return_tensors="pt")
        probs.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
probs = np.vstack(probs)

preds = probs.argmax(1)
conf = probs.max(1)
labels = np.array(test["label"])


mistakes = Counter((id2label[l], id2label[p])
                   for l, p in zip(labels, preds) if l != p)
print("\nTop confusions (true -> predicted):")
for (true, pred), n in mistakes.most_common(8):
    print(f"{n:3d}  {true} -> {pred}")


print("\nCut-off | handled automatically | accuracy on those")
for t in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]:
    keep = conf >= t
    print(f"{t:7.2f} | {keep.mean():21.1%} | {(preds[keep] == labels[keep]).mean():.1%}")