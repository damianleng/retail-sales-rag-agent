// Types and calls for the agent API (agent/api.py), reached through the /api proxy.

export type Config = "A" | "B" | "C" | "D" | "E";
export type AnswerType =
  | "single_value" | "bar_chart" | "line_chart" | "grouped_bar_chart" | "table" | "error";
export type Row = Record<string, string | number | boolean | null>;

export interface AgentResult {
  answer: string;
  answer_type: AnswerType;
  data: Row[];
}

export interface TraceStep {
  tool: string;
  args: Record<string, unknown>;
  result: string;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  llm_calls: number;
}

export interface AskResponse {
  run_id?: string | null;
  config: Config;
  config_label: string;
  model: string;
  question: string;
  resolved_question: string;
  result: AgentResult;
  trace: TraceStep[];
  usage: Usage;
  latency_ms: number;
}

export interface Turn {
  role: "user" | "assistant";
  content: string;
}

export interface Health {
  status: "ok" | "degraded";
  model: string;
  lake?: { tables: string[]; data_end: string } | string;
  documents?: number;
}

export const CONFIGS: { id: Config; label: string; detail: string }[] = [
  { id: "A", label: "Plain LLM", detail: "No data access: the lower bound" },
  { id: "B", label: "Text-to-SQL", detail: "One SQL query, then an answer" },
  { id: "C", label: "ReAct + SQL", detail: "Agent loop with SQL and a calculator" },
  { id: "D", label: "SQL + Retrieval", detail: "Agent loop with SQL, a calculator and reference document search" },
  { id: "E", label: "Full system", detail: "Agent loop with SQL, a calculator, document search and demand forecasts" },
];

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep the status text */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function getHealth(): Promise<Health> {
  return request<Health>("/health");
}

export async function ask(question: string, history: Turn[], config: Config, signal?: AbortSignal) {
  return request<AskResponse>("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history, config }),
    signal,
  });
}
