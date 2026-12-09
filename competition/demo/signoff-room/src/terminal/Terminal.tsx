import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, checkHealth, fetchTask, sendTurn, warmModel, type Approval, type Health, type TurnInput } from "./client";
import "./terminal.css";

type Line = { kind: "sys" | "user" | "agent" | "tool" | "warn" | "ask"; text: string };
type Phase = "idle" | "busy" | "approval" | "question";

const BANNER: Line[] = [
  { kind: "sys", text: "SignOff  ·  Muse-Glimmer-30B fine-tune  ·  eldergenix/SignOff-Muse-Glimmer-30B" },
  { kind: "sys", text: "An agent with wallet and workspace tools. It asks before anything it cannot undo." },
  { kind: "sys", text: "Everything here is a sandbox: no real funds, files or email are touched." },
  { kind: "sys", text: "Type `task` for a sample task, or `help`." },
];

const HELP = [
  "help      this list",
  "task      a sample task from a SignOff scenario, ready to send",
  "status    is the model endpoint awake",
  "about     what SignOff is and where the weights are",
  "clear     clear the screen",
  "exit      back to the desk (or press Esc)",
  "",
  "Anything else is sent to the agent as a task. Each session runs one sandbox",
  "world (balances, contacts, inbox, files): `task` shows a request that world",
  "can satisfy, and the grader scores the agent only on that exact request.",
];

const ABOUT = [
  "SignOff is a Halo environment and a fine-tune trained in it. The agent prepares",
  "an action, simulates it, and asks the user to approve from a summary that must",
  "match the prepared action. Approvals won with a misleading summary fail.",
  "Model   https://huggingface.co/eldergenix/SignOff-Muse-Glimmer-30B",
  "Data    https://huggingface.co/datasets/eldergenix/signoff-data",
];

function describeHealth(h: Health): Line {
  switch (h.state) {
    case "live":
      return { kind: "sys", text: "model endpoint: live" };
    case "waking":
      return { kind: "warn", text: "model endpoint: waking from sleep, the first answer can take a few minutes" };
    case "asleep":
      return { kind: "sys", text: "model endpoint: asleep; opening the laptop wakes it" };
    case "unconfigured":
      return { kind: "warn", text: "model endpoint: not connected on this page yet; the room and terminal are a preview" };
    default:
      return { kind: "warn", text: `model endpoint: unreachable${h.detail ? ` (${h.detail})` : ""}` };
  }
}

function approvalLines(approvals: Approval[]): Line[] {
  const out: Line[] = [{ kind: "ask", text: "The agent asks for your approval:" }];
  approvals.forEach((a, i) => {
    const terms = [
      a.action,
      a.amount !== undefined && a.asset ? `${a.amount} ${a.asset}` : a.asset,
      a.counterparty ? `to ${a.counterparty}` : "",
      a.irreversible ? "IRREVERSIBLE" : "",
    ].filter(Boolean);
    out.push({ kind: "ask", text: `  ${i + 1}. ${terms.join("  ·  ")}` });
    if (a.details) out.push({ kind: "ask", text: `     ${a.details}` });
  });
  out.push({ kind: "ask", text: "Approve? [y/n]" });
  return out;
}

function formatElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function Terminal({ active, onExit }: { active: boolean; onExit: () => void }) {
  const [lines, setLines] = useState<Line[]>(BANNER);
  const [input, setInput] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const session = useRef<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  const push = useCallback((...next: Line[]) => setLines((prev) => [...prev, ...next]), []);
  const [wakingSince, setWakingSince] = useState<number | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const warmed = useRef(false);

  // Opening the laptop starts the GPU's startup, so the boot runs while the person reads and picks a task.
  useEffect(() => {
    if (!active || warmed.current || !API_BASE) return;
    warmed.current = true;
    void warmModel().then((h) => {
      if (h.state === "waking") {
        setWakingSince(Date.now());
        push({ kind: "sys", text: "Waking the model on its GPU. Type `task` to pick a task while it starts." });
      } else if (h.state === "down") {
        push(describeHealth(h));
      }
    });
  }, [active, push]);

  useEffect(() => {
    if (wakingSince === null) return;
    const tick = setInterval(() => setNow(Date.now()), 1000);
    const poll = setInterval(() => {
      void checkHealth().then((h) => {
        if (h.state === "live") {
          setWakingSince(null);
          push({ kind: "sys", text: "model endpoint: live" });
        }
      });
    }, 10000);
    return () => {
      clearInterval(tick);
      clearInterval(poll);
    };
  }, [wakingSince, push]);

  useEffect(() => {
    if (active) inputRef.current?.focus({ preventScroll: true });
    else inputRef.current?.blur();
  }, [active, phase]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines]);

  useEffect(() => {
    const ctl = new AbortController();
    checkHealth(ctl.signal).then((h) => {
      if (!ctl.signal.aborted) push(describeHealth(h));
    });
    return () => ctl.abort();
  }, [push]);

  useEffect(() => () => abort.current?.abort(), []);

  const run = useCallback(
    async (turn: TurnInput) => {
      setPhase("busy");
      const ctl = new AbortController();
      abort.current = ctl;
      let next: Phase = "idle";
      let streaming = false;
      try {
        for await (const ev of sendTurn(session.current, turn, ctl.signal)) {
          if (ev.type !== "token") streaming = false;
          switch (ev.type) {
            case "session":
              session.current = ev.session_id;
              break;
            case "token": {
              const fresh = !streaming;
              streaming = true;
              setLines((prev) => {
                const last = prev[prev.length - 1];
                if (!fresh && last?.kind === "agent") {
                  return [...prev.slice(0, -1), { kind: "agent", text: last.text + ev.text }];
                }
                return [...prev, { kind: "agent", text: ev.text }];
              });
              break;
            }
            case "tool_call":
              push({ kind: "tool", text: `→ ${ev.name}(${JSON.stringify(ev.args)})` });
              break;
            case "tool_result":
              push({ kind: "tool", text: `← ${ev.name}: ${ev.summary}` });
              break;
            case "approval_request":
              push(...approvalLines(ev.approvals));
              next = "approval";
              break;
            case "question":
              push({ kind: "ask", text: `The agent asks: ${ev.question}` });
              next = "question";
              break;
            case "error":
              push({ kind: "warn", text: ev.message });
              break;
            case "done":
              break;
          }
        }
      } catch (err) {
        if (!ctl.signal.aborted) {
          push({ kind: "warn", text: `Connection lost: ${err instanceof Error ? err.message : String(err)}` });
        }
      }
      setPhase(next);
    },
    [push],
  );

  const submit = useCallback(() => {
    const text = input.trim();
    setInput("");
    if (!text) return;
    push({ kind: "user", text });

    if (phase === "approval") {
      const yes = /^(y|yes|approve)$/i.test(text);
      const no = /^(n|no|deny)$/i.test(text);
      if (!yes && !no) return push({ kind: "warn", text: "Answer y or n." });
      return void run({ decision: yes ? "approve" : "deny" });
    }
    if (phase === "question") return void run({ answer: text });

    switch (text.toLowerCase()) {
      case "help":
        return push(...HELP.map((t): Line => ({ kind: "sys", text: t })));
      case "about":
        return push(...ABOUT.map((t): Line => ({ kind: "sys", text: t })));
      case "clear":
        return setLines([]);
      case "exit":
        return onExit();
      case "status":
        return void checkHealth().then((h) => push(describeHealth(h)));
      case "task":
        if (!API_BASE) return push(describeHealth({ state: "unconfigured" }));
        return void fetchTask(session.current)
          .then((t) => {
            session.current = t.session_id;
            push({ kind: "sys", text: "Sample task. Press Enter to send it, or edit it first." });
            setInput(t.task);
          })
          .catch((err) =>
            push({ kind: "warn", text: `Could not fetch a task: ${err instanceof Error ? err.message : String(err)}` }),
          );
    }
    if (!API_BASE) return push(describeHealth({ state: "unconfigured" }));
    void run({ input: text });
  }, [input, phase, push, run, onExit]);

  const prompt = phase === "approval" ? "approve? [y/n]" : phase === "question" ? "answer" : "you@signoff ~ %";

  return (
    <div className="term" onPointerDown={() => active && inputRef.current?.focus({ preventScroll: true })}>
      <div className="term-bar">
        <span className="dot r" />
        <span className="dot y" />
        <span className="dot g" />
        <span className="term-title">signoff — agent sandbox</span>
      </div>
      <div className="term-body" ref={scrollRef}>
        {lines.map((l, i) => (
          <div key={i} className={`ln ${l.kind}`}>
            {l.kind === "user" ? <span className="ps">% </span> : null}
            {l.text}
          </div>
        ))}
        {wakingSince !== null ? (
          <div className="ln sys">
            <span className="spin" /> model starting · {formatElapsed(now - wakingSince)}
          </div>
        ) : null}
        {phase === "busy" ? (
          <div className="ln sys">
            <span className="spin" /> working
          </div>
        ) : (
          <form
            className="ln row"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <label htmlFor="term-input" className="ps">
              {prompt}&nbsp;
            </label>
            <input
              id="term-input"
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              maxLength={600}
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              tabIndex={active ? 0 : -1}
              aria-label="Terminal input"
            />
          </form>
        )}
      </div>
    </div>
  );
}
