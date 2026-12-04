import type { TraceStep } from "../api";

const TOOL_NAMES: Record<string, string> = {
  sql_query: "SQL query",
  compute: "Calculation",
  retrieve_context: "Document search",
  get_forecast: "Forecast lookup",
};

function prettyResult(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function StepArgs({ step }: { step: TraceStep }) {
  const sql = step.args.sql;
  if (typeof sql === "string") return <pre className="code">{sql.trim()}</pre>;
  const expression = step.args.expression;
  if (typeof expression === "string") return <pre className="code">{expression}</pre>;
  return <pre className="code">{JSON.stringify(step.args, null, 2)}</pre>;
}

export function Trace({ steps }: { steps: TraceStep[] }) {
  if (!steps.length) return null;
  return (
    <details className="trace">
      <summary>
        {steps.length} {steps.length === 1 ? "step" : "steps"}:{" "}
        {steps.map((s) => TOOL_NAMES[s.tool] ?? s.tool).join(" → ")}
      </summary>
      <ol>
        {steps.map((step, i) => (
          <li key={i}>
            <div className="trace-tool">{TOOL_NAMES[step.tool] ?? step.tool}</div>
            <StepArgs step={step} />
            <details className="trace-result">
              <summary>Result</summary>
              <pre className="code">{prettyResult(step.result)}</pre>
            </details>
          </li>
        ))}
      </ol>
    </details>
  );
}
