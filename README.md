# TicketDesk

AI triage for customer support. It reads a customer message, detects the intent,
routes it to the right team, and sends it to a human when it isn't confident.

![Routed ticket](screenshots/routed.png)
![Human review](screenshots/human-review.png)

## Features
- Classifies messages into 77 banking intents (fine-tuned DistilBERT)
- Routes tickets to teams, with a configurable confidence cut-off
- Escalates low-confidence tickets to **Human Review**
- Shows the top 3 model guesses and similar past tickets (FAISS)
- React interface with an adjustable cut-off slider

## Results (Banking77 test set)
| Metric | Value |
|---|---|
| Accuracy | 92.8% |
| Macro-F1 | 0.928 |

Effect of the confidence cut-off:

| Cut-off | Handled automatically | Accuracy on those |
|---|---|---|
| 0.00 | 100% | 92.8% |
| 0.80 (default) | 91.9% | 96.9% |
| 0.95 | 84.1% | 98.3% |

The most common errors are between `why_verify_identity` and `verify_my_identity`,
two intents that are close in meaning.

## Limitations
The model only knows the 77 banking intents. Unrelated messages are usually sent
to human review because of low confidence, but this isn't guaranteed.

## Tech stack
Python, PyTorch, Hugging Face Transformers, FAISS, FastAPI, React (Vite)

## Run locally
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python train.py          # trains and saves ./model
python evaluate.py       # metrics and cut-off table
uvicorn api:app          # starts the API on port 8000
```
In a second terminal:
```bash
cd frontend && npm install && npm run dev
```
Open http://localhost:5173

## Project structure
- `train.py`: fine-tunes DistilBERT
- `evaluate.py`: error analysis and confidence cut-offs
- `router.py`: intent to team routing and the escalation rule
- `similar.py`: FAISS similar-ticket search
- `api.py`: FastAPI service
- `frontend/`: React interface

## Dataset
[Banking77](https://huggingface.co/datasets/mteb/banking77)