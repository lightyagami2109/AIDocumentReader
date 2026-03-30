import { useEffect, useMemo, useRef, useState } from "react";
import { askQuestion, uploadPdf } from "./api";

const TEST_QUERIES = [
  "how to deal with brokerage houses?",
  "what is theory of diversification?",
  "how to become intelligent investor?",
  "how to do business valuation?",
  "what is putting all eggs in one basket analogy?",
];

export default function App() {
  /* ---- upload state ---- */
  const [pdfFile, setPdfFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState("No PDF uploaded yet");
  const [hasPdf, setHasPdf] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [pdfMeta, setPdfMeta] = useState(null);
  const [dragging, setDragging] = useState(false);

  /* ---- chat state ---- */
  const [messages, setMessages] = useState([]); // { role: 'user'|'ai', text, chunks? }
  const [question, setQuestion] = useState("");
  const [isAsking, setIsAsking] = useState(false);
  const [error, setError] = useState("");

  /* ---- mobile sidebar ---- */
  const [sidebarOpen, setSidebarOpen] = useState(false);

  /* ---- sources toggle per message ---- */
  const [expandedSources, setExpandedSources] = useState({}); // msgIndex -> bool

  const fileRef = useRef(null);
  const chatEndRef = useRef(null);

  const canAsk = useMemo(
    () => hasPdf && question.trim().length > 0 && !isAsking,
    [hasPdf, question, isAsking]
  );

  /* auto-scroll chat */
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAsking]);

  /* ---- handlers ---- */

  function handleFileChange(e) {
    const f = e.target.files?.[0] || null;
    setPdfFile(f);
    if (f) setUploadStatus(`Selected: ${f.name}`);
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f && f.type === "application/pdf") {
      setPdfFile(f);
      setUploadStatus(`Selected: ${f.name}`);
    }
  }

  async function handleUpload() {
    if (!pdfFile) return;
    setError("");
    setIsUploading(true);
    setPdfMeta(null);
    setUploadStatus("Processing PDF…");
    setHasPdf(false);

    try {
      const data = await uploadPdf(pdfFile);
      if (!data.ok) {
        setUploadStatus("Upload failed");
        setError(data.error || "Upload failed");
        return;
      }
      setPdfMeta({
        filename: data.filename,
        num_chunks: data.num_chunks,
        embedding_dim: data.embedding_dim,
      });
      setUploadStatus("PDF processed & ready");
      setHasPdf(true);
      setMessages([]);
    } catch (e) {
      setUploadStatus("Upload failed");
      setError(String(e));
    } finally {
      setIsUploading(false);
    }
  }

  async function handleAsk(q) {
    const text = (q || question).trim();
    if (!text || !hasPdf) return;

    setError("");
    setQuestion("");
    setIsAsking(true);
    setSidebarOpen(false);

    // add user message
    setMessages((prev) => [...prev, { role: "user", text }]);

    try {
      const data = await askQuestion(text, 5);
      if (!data.ok) {
        setError(data.error || "Something went wrong");
        setIsAsking(false);
        return;
      }
      setMessages((prev) => [
        ...prev,
        {
          role: "ai",
          text: data.answer || "",
          chunks: (data.retrieved || []).map((r) => ({
            index: r.chunk_index,
            score: r.score,
            text: r.text,
          })),
        },
      ]);
    } catch (e) {
      setError(String(e));
    } finally {
      setIsAsking(false);
    }
  }

  function toggleSources(idx) {
    setExpandedSources((prev) => ({ ...prev, [idx]: !prev[idx] }));
  }

  function handleInputKey(e) {
    if (e.key === "Enter" && !e.shiftKey && canAsk) {
      e.preventDefault();
      handleAsk();
    }
  }

  /* ---- render ---- */

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className={`sidebar${sidebarOpen ? " open" : ""}`}>
        <div className="sidebar-header">
          <div className="logo">
            <div className="logo-icon">D</div>
            <div className="logo-text">DocuMind</div>
          </div>
          <p className="logo-sub">
            Upload a PDF → Chunks & Embeddings → Gemini answers from context
          </p>
        </div>

        <div className="sidebar-body">
          {/* Upload zone */}
          <div
            className={`upload-zone${dragging ? " dragging" : ""}`}
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
          >
            <span className="upload-icon">📄</span>
            <div className="upload-label">
              {pdfFile ? pdfFile.name : "Drag & Drop PDF"}
            </div>
            <div className="upload-hint">or click to browse</div>
            <input
              ref={fileRef}
              className="upload-file-input"
              type="file"
              accept="application/pdf"
              onChange={handleFileChange}
            />
          </div>

          <button
            className="upload-btn"
            onClick={handleUpload}
            disabled={!pdfFile || isUploading}
          >
            {isUploading ? (
              <span className="upload-btn-inner">
                <span className="spinner-sm" />
                Processing…
              </span>
            ) : (
              "Upload & Process"
            )}
          </button>

          {/* Status */}
          <div className="upload-status">
            <span className={`status-dot${hasPdf ? " ready" : ""}`} />
            <div>
              <div>{uploadStatus}</div>
              {pdfMeta && (
                <div className="upload-meta">
                  {pdfMeta.num_chunks} chunks · dim {pdfMeta.embedding_dim}
                </div>
              )}
            </div>
          </div>

          <div className="sidebar-divider" />

          {/* Test queries */}
          <div className="sidebar-section-title">Test Questions</div>
          <div className="test-chips">
            {TEST_QUERIES.map((q) => (
              <button
                key={q}
                className="test-chip"
                disabled={!hasPdf || isAsking}
                onClick={() => handleAsk(q)}
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      </aside>

      {/* Main chat area */}
      <main className="main">
        <div className="topbar">
          <div className="topbar-title">Conversation</div>
          {hasPdf && pdfMeta && (
            <div className="topbar-badge">
              📎 {pdfMeta.filename}
            </div>
          )}
        </div>

        <div className="chat-area">
          {messages.length === 0 && !isAsking ? (
            <div className="chat-empty">
              <span className="chat-empty-icon">💬</span>
              <div className="chat-empty-text">
                {hasPdf
                  ? "Ask a question about your PDF"
                  : "Upload a PDF to get started"}
              </div>
              <div className="chat-empty-sub">
                {hasPdf
                  ? "Type below or click a test question in the sidebar"
                  : "Use the sidebar on the left to upload a PDF document, then start asking questions"}
              </div>
            </div>
          ) : (
            <>
              {messages.map((msg, i) => (
                <div key={i} className={`msg-row ${msg.role}`}>
                  <div className="msg-bubble">
                    <div className="msg-label">
                      {msg.role === "user" ? "You" : "DocuMind"}
                    </div>
                    <div className="msg-text">{msg.text}</div>

                    {/* Source chunks for AI messages */}
                    {msg.role === "ai" && msg.chunks && msg.chunks.length > 0 && (
                      <>
                        <button
                          className="sources-toggle"
                          onClick={() => toggleSources(i)}
                        >
                          {expandedSources[i] ? "▾" : "▸"}{" "}
                          {msg.chunks.length} source
                          {msg.chunks.length !== 1 ? "s" : ""}
                        </button>

                        {expandedSources[i] && (
                          <div className="sources-list">
                            {msg.chunks.map((c, ci) => (
                              <div key={ci} className="source-card">
                                <div className="source-meta">
                                  Chunk #{c.index} · score{" "}
                                  {Number(c.score).toFixed(4)}
                                </div>
                                <div className="source-text">{c.text}</div>
                              </div>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              ))}

              {isAsking && (
                <div className="thinking-row">
                  <div className="thinking-bubble">
                    <span className="thinking-dot" />
                    <span className="thinking-dot" />
                    <span className="thinking-dot" />
                  </div>
                </div>
              )}
            </>
          )}
          <div ref={chatEndRef} />
        </div>

        {error && <div className="error-toast">⚠ {error}</div>}

        <div className="input-bar">
          <input
            className="input-field"
            placeholder={
              hasPdf
                ? "Ask a question about the document…"
                : "Upload a PDF first…"
            }
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleInputKey}
            disabled={!hasPdf || isAsking}
          />
          <button
            className="send-btn"
            onClick={() => handleAsk()}
            disabled={!canAsk}
            title="Send"
          >
            ➤
          </button>
        </div>
      </main>

      {/* Mobile sidebar toggle */}
      <button
        className="mobile-toggle"
        onClick={() => setSidebarOpen((p) => !p)}
      >
        {sidebarOpen ? "✕" : "☰"}
      </button>
    </div>
  );
}
