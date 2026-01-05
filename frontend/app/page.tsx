"use client";

import { useState } from "react";

export default function Page() {
  const [smiles1, setSmiles1] = useState("");
  const [smiles2, setSmiles2] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<any>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);

    try {
      const res = await fetch("http://localhost:5000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ smiles1, smiles2 }),
});

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");

      setResult(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const percentage = result?.percentage ?? 0;

  return (
    <>
      <style>{`
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
          font-family: Segoe UI, sans-serif;
          background: linear-gradient(135deg, #667eea, #764ba2);
        }
        .container {
          background: white;
          border-radius: 15px;
          box-shadow: 0 20px 60px rgba(0,0,0,.3);
          max-width: 800px;
          padding: 40px;
          margin: 40px auto;
        }
        input {
          width: 100%;
          padding: 12px;
          margin-bottom: 10px;
        }
        button {
          padding: 12px;
          font-weight: 600;
          cursor: pointer;
        }
        .result {
          margin-top: 30px;
          padding: 20px;
          background: #f8f9fa;
          border-left: 5px solid #667eea;
        }
        .prediction-fill {
          height: 10px;
          background: linear-gradient(90deg,#667eea,#764ba2);
        }
      `}</style>

      <div className="container">
        <h1>💊 Drug Interaction Predictor</h1>
        <p>Predict potential interactions between two drugs using Graph Neural Networks</p>

        <form onSubmit={handleSubmit}>
          <input
            placeholder="Drug 1 SMILES"
            value={smiles1}
            onChange={(e) => setSmiles1(e.target.value)}
            required
          />
          <input
            placeholder="Drug 2 SMILES"
            value={smiles2}
            onChange={(e) => setSmiles2(e.target.value)}
            required
          />

          <button type="submit" disabled={loading}>
            Predict Interaction
          </button>
        </form>

        {loading && <p>Analyzing drug structures…</p>}

        {error && <p style={{ color: "red" }}>{error}</p>}

        {result && (
          <div className="result">
            <h3>{percentage.toFixed(1)}%</h3>
            <div style={{ background: "#e0e0e0" }}>
              <div
                className="prediction-fill"
                style={{ width: `${percentage}%` }}
              />
            </div>
            <p>
              {percentage < 30
                ? "🟢 Low Interaction Risk"
                : percentage < 70
                ? "🟡 Moderate Interaction Risk"
                : "🔴 High Interaction Risk"}
            </p>
            <code>{smiles1}</code>
            <br />
            <code>{smiles2}</code>
          </div>
        )}
      </div>
    </>
  );
}
