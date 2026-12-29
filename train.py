import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score , f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments)

data = load_dataset("mteb/banking77")
id2label = {row["label"]: row["label_text"] for row in data["train"]}
label2id = {name: i for i, name in id2label.items()}

name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
data = data.map(lambda b: tokenizer(b["text"], truncation=True), batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=len(id2label), id2label=id2label, label2id=label2id)

def compute_metrics(result):
    logits, labels = result
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro")}

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=4,
    per_device_train_batch_size=16,
    learning_rate=5e-5,
    save_strategy="no",
    logging_steps=100,
)

trainer = Trainer(model=model, args=args, train_dataset=data["train"],
                  eval_dataset=data["test"], processing_class=tokenizer,
                  compute_metrics=compute_metrics)

trainer.train()
print(trainer.evaluate())
trainer.save_model("model")