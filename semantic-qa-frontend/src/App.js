import React, { useState } from "react";

function App() {
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState("");
  const [validation, setValidation] = useState("");
  const [context, setContext] = useState([]);
  const [loading, setLoading] = useState(false);

  const handleAsk = async (e) => {
    e.preventDefault();
    setLoading(true);
    setAnswer("");
    setValidation("");
    setContext([]);
    const res = await fetch("http://localhost:8000/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const data = await res.json();
    setAnswer(data.answer);
    setValidation(data.validation);
    setContext(data.relevant_context || []);
    setLoading(false);
  };

  return (
    <div style={{ maxWidth: 600, margin: "2rem auto", fontFamily: "sans-serif" }}>
      <h1>Semantic QA (Multi-Agentic)</h1>
      <form onSubmit={handleAsk}>
        <input
          style={{ width: "80%", padding: 8 }}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a question..."
        />
        <button type="submit" style={{ padding: 8, marginLeft: 8 }} disabled={loading}>
          {loading ? "Thinking..." : "Ask"}
        </button>
      </form>
      {answer && (
        <div style={{ marginTop: 24 }}>
          <h2>Answer</h2>
          <div style={{ background: "#f0f0f0", padding: 12, borderRadius: 4 }}>{answer}</div>
          {validation && (
            <>
              <h3>Validation</h3>
              <div style={{ background: "#e0ffe0", padding: 12, borderRadius: 4 }}>{validation}</div>
            </>
          )}
          {context.length > 0 && (
            <>
              <h3>Relevant Context</h3>
              <ul>
                {context.map((chunk, i) => (
                  <li key={i} style={{ marginBottom: 8 }}>{chunk}</li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
