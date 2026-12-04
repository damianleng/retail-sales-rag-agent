import { useEffect, useRef, useState } from "react";
import { ask, CONFIGS, getHealth, type AskResponse, type Config, type Health, type Turn } from "./api";
import { AnswerChart } from "./components/AnswerChart";
import { Trace } from "./components/Trace";

const HISTORY_TURNS = 6; // earlier turns sent with each question, for follow-ups

// Starting questions; their checked answers are listed in the README.
const SUGGESTIONS = [
  "Which 5 departments had the highest revenue in California in 2015?",
  "What is the SNAP lift for FOODS units in Wisconsin over the whole dataset?",
  "What was the event effect of the 2016 Super Bowl on total units across all stores?",
  "What is the forecast demand for HOUSEHOLD at store CA_3 over the next 4 weeks?",
];

type Message =
  | { id: number; role: "user"; text: string; config: Config }
  | { id: number; role: "assistant"; response: AskResponse }
  | { id: number; role: "failed"; text: string };

function HealthStatus({ health, error }: { health: Health | null; error: string | null }) {
  if (error) return <span className="status down">Agent unavailable: {error}</span>;
  if (!health) return <span className="status">Connecting…</span>;
  const lake = typeof health.lake === "object" ? health.lake : null;
  return (
    <span className={`status ${health.status === "ok" ? "up" : "down"}`}>
      {health.status === "ok" ? "Agent online" : "Agent degraded"} · {health.model}
      {lake && <> · data to {lake.data_end}</>}
      {typeof health.documents === "number" && <> · {health.documents} reference docs</>}
    </span>
  );
}

function AssistantMessage({ r }: { r: AskResponse }) {
  const { result, usage } = r;
  return (
    <article className={`msg assistant ${result.answer_type === "error" ? "error" : ""}`}>
      {r.resolved_question !== r.question && (
        <p className="resolved">Read as: {r.resolved_question}</p>
      )}
      <p className="answer">{result.answer}</p>
      {result.answer_type !== "error" && <AnswerChart type={result.answer_type} rows={result.data} />}
      <Trace steps={r.trace} />
      <footer className="meta">
        {r.config} · {r.config_label} · {(r.latency_ms / 1000).toFixed(1)} s · {usage.llm_calls}{" "}
        {usage.llm_calls === 1 ? "model call" : "model calls"} · {usage.input_tokens.toLocaleString()} in /{" "}
        {usage.output_tokens.toLocaleString()} out tokens
      </footer>
    </article>
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [config, setConfig] = useState<Config>("E");
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busySince, setBusySince] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const nextId = useRef(1);

  // Check the agent on load, and every 5 s while it is unreachable (e.g. still starting).
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const check = () =>
      getHealth()
        .then((h) => { setHealth(h); setHealthError(null); })
        .catch((e: Error) => { setHealthError(e.message); timer = setTimeout(check, 5000); });
    check();
    return () => clearTimeout(timer);
  }, []);

  useEffect(() => {
    if (busySince === null) return;
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, [busySince]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busySince]);

  function history(): Turn[] {
    const turns: Turn[] = [];
    for (const m of messages) {
      if (m.role === "user") turns.push({ role: "user", content: m.text });
      else if (m.role === "assistant") turns.push({ role: "assistant", content: m.response.result.answer });
    }
    return turns.slice(-HISTORY_TURNS);
  }

  async function submit() {
    const question = draft.trim();
    if (!question || busySince !== null) return;
    const past = history();
    setMessages((m) => [...m, { id: nextId.current++, role: "user", text: question, config }]);
    setDraft("");
    setBusySince(Date.now());
    setNow(Date.now());
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const response = await ask(question, past, config, controller.signal);
      setMessages((m) => [...m, { id: nextId.current++, role: "assistant", response }]);
    } catch (e) {
      const text = controller.signal.aborted ? "Stopped." : `Request failed: ${(e as Error).message}`;
      setMessages((m) => [...m, { id: nextId.current++, role: "failed", text }]);
    } finally {
      setBusySince(null);
      abortRef.current = null;
    }
  }

  const lake = health && typeof health.lake === "object" ? health.lake : null;
  const active = CONFIGS.find((c) => c.id === config)!;

  return (
    <div className="app">
      <header className="topbar">
        <div className="container">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">M5</span>
            <div>
              <h1>Retail Sales Agent</h1>
              <p className="subtitle">M5 sales data · 10 stores in CA, TX and WI · 3,049 items</p>
            </div>
          </div>
          <HealthStatus health={health} error={healthError} />
        </div>
      </header>

      <main className="thread" aria-live="polite">
        <div className="container">
        {messages.length === 0 && (
          <div className="empty">
            <h2>Ask about sales, stores, events or forecasts</h2>
            <p>
              Answers come with the data behind them and the steps the agent took.
              {lake && <> Sales data runs from 2011-01-29 to {lake.data_end}.</>}
            </p>
            <div className="suggestions">
              {SUGGESTIONS.map((q) => (
                <button key={q} type="button" className="suggestion" onClick={() => setDraft(q)}>{q}</button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m) =>
          m.role === "user" ? (
            <article key={m.id} className="msg user">
              <p>{m.text}</p>
              <span className="msg-config">{m.config}</span>
            </article>
          ) : m.role === "assistant" ? (
            <AssistantMessage key={m.id} r={m.response} />
          ) : (
            <article key={m.id} className="msg failed">{m.text}</article>
          ),
        )}
        {busySince !== null && (
          <div className="working">
            Working with {active.label}… {Math.round((now - busySince) / 1000)} s
            <button className="link" onClick={() => abortRef.current?.abort()}>Stop</button>
          </div>
        )}
        <div ref={endRef} />
        </div>
      </main>

      <footer className="composer">
        <div className="container">
        <div className="config-picker" role="radiogroup" aria-label="Agent configuration">
          {CONFIGS.map((c) => (
            <button key={c.id} role="radio" aria-checked={config === c.id} title={c.detail}
              className={config === c.id ? "active" : ""} onClick={() => setConfig(c.id)}>
              <span className="config-id">{c.id}</span> {c.label}
            </button>
          ))}
        </div>
        <p className="config-detail">{active.detail}</p>
        <form className="ask" onSubmit={(e) => { e.preventDefault(); submit(); }}>
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
            }}
            rows={2}
            maxLength={2000}
            aria-label="Question"
            disabled={busySince !== null}
          />
          <button type="submit" className="send" disabled={!draft.trim() || busySince !== null}>Ask</button>
        </form>
        </div>
      </footer>
    </div>
  );
}
