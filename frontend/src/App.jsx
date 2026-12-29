import { useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";
const pretty = (s) => s.replaceAll("_", " ");

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function submit() {
    if (!text.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API}/triage`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!res.ok) throw new Error("Server error " + res.status);
      setResult(await res.json());
    } catch (e) {
      setResult(null);
      setError("Could not reach the API. Is uvicorn running?");
    } finally {
      setLoading(false);
    }
  }

  const human = result && result.team === "Human Review";

  return (
    <div className="page">
      <h1>TicketDesk</h1>
      <p className="sub">Type a customer message and see where it should go.</p>

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="e.g. My card has not arrived yet"
      />
      <button onClick={submit} disabled={loading}>
        {loading ? "Checking..." : "Triage"}
      </button>
      {error && <p className="error">{error}</p>}

      {result && (
        <div className="card">
          <span className={human ? "badge human" : "badge"}>{result.team}</span>
          <p>
            <strong>Detected intent:</strong> {pretty(result.intent)}
          </p>
          <div>Confidence: {(result.confidence * 100).toFixed(1)}%</div>
          <div className="bar">
            <div style={{ width: `${result.confidence * 100}%` }} />
          </div>
          {human && (
            <p>The model isn't sure enough, so a person should review this one.</p>
          )}
          <h3>Similar past messages</h3>
          {result.similar.map((s, i) => (
            <div className="similar" key={i}>
              {s.message}
              <br />
              <small>{pretty(s.intent)} · similarity {s.similarity}</small>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}