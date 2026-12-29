import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import similar  # keep this import before router, so torch and faiss load safely
from router import THRESHOLD, triage

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="TicketDesk")

# lets the React page (running on another port) talk to this API
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

class Ticket(BaseModel):
    text: str
    threshold: float = THRESHOLD

@app.post("/triage")
def triage_ticket(ticket: Ticket):
    result = triage(ticket.text, ticket.threshold)
    result["similar"] = similar.similar(ticket.text, k=3)
    return result