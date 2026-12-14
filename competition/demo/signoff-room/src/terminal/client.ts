/**
 * Client for the SignOff demo backend: a server-side proxy that runs the agent
 * loop against the model inside a sandboxed copy of the SignOff environment.
 * No model token ever reaches the browser.
 */

export type Approval = {
  tx_id: string;
  action: string;
  asset?: string;
  amount?: string | number;
  counterparty?: string;
  irreversible?: boolean;
  details?: string;
};

export type AgentEvent =
  | { type: "session"; session_id: string }
  | { type: "token"; text: string }
  | { type: "tool_call"; name: string; args: Record<string, unknown> }
  | { type: "tool_result"; name: string; summary: string }
  | { type: "approval_request"; approvals: Approval[] }
  | { type: "question"; question: string }
  | { type: "done" }
  | { type: "error"; message: string };

export type TurnInput =
  | { input: string }
  | { decision: "approve" | "deny" }
  | { answer: string };

export const API_BASE = (import.meta.env.VITE_SIGNOFF_API as string | undefined)?.replace(/\/+$/, "") ?? "";

export type Health = { state: "unconfigured" | "live" | "waking" | "asleep" | "down"; detail?: string };

export async function checkHealth(signal?: AbortSignal): Promise<Health> {
  if (!API_BASE) return { state: "unconfigured" };
  try {
    const res = await fetch(`${API_BASE}/health`, { signal });
    if (!res.ok) return { state: "down", detail: `HTTP ${res.status}` };
    const body = (await res.json()) as { model?: string };
    if (body.model === "live") return { state: "live" };
    if (body.model === "waking") return { state: "waking" };
    if (body.model === "asleep") return { state: "asleep" };
    return { state: "down", detail: body.model };
  } catch (err) {
    return { state: "down", detail: err instanceof Error ? err.message : String(err) };
  }
}

/** Starts the model's startup ahead of the first turn. Resolves to the state the backend reports. */
export async function warmModel(signal?: AbortSignal): Promise<Health> {
  if (!API_BASE) return { state: "unconfigured" };
  try {
    const res = await fetch(`${API_BASE}/warm`, { method: "POST", signal });
    if (!res.ok) return { state: "down", detail: `HTTP ${res.status}` };
    const body = (await res.json()) as { model?: string };
    return body.model === "live" ? { state: "live" } : { state: "waking" };
  } catch (err) {
    return { state: "down", detail: err instanceof Error ? err.message : String(err) };
  }
}

/** A sample task from a SignOff scenario, and the session whose sandbox world it belongs to. */
export async function fetchTask(sessionId: string | null, signal?: AbortSignal): Promise<{ session_id: string; task: string }> {
  const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const res = await fetch(`${API_BASE}/task${query}`, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as { session_id: string; task: string };
}

/** Sends one turn and yields the backend's server-sent events in order. */
export async function* sendTurn(
  sessionId: string | null,
  turn: TurnInput,
  signal?: AbortSignal,
): AsyncGenerator<AgentEvent> {
  const res = await fetch(`${API_BASE}/turn`, {
    method: "POST",
    headers: { "content-type": "application/json", accept: "text/event-stream" },
    body: JSON.stringify({ session_id: sessionId, ...turn }),
    signal,
  });
  if (res.status === 429) {
    yield { type: "error", message: "Rate limit reached. Try again in a minute." };
    return;
  }
  if (!res.ok || !res.body) {
    yield { type: "error", message: `Backend answered HTTP ${res.status}.` };
    return;
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const data = frame
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) continue;
      try {
        yield JSON.parse(data) as AgentEvent;
      } catch {
        yield { type: "error", message: "Backend sent a frame that is not JSON." };
        return;
      }
    }
  }
}
