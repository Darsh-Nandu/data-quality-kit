import { useCallback, useId, useRef, useState, type ReactNode } from "react";
import type { DriftLevel, Severity } from "./types";

const MARKS: Record<string, [string, string]> = {
  fail: ["bad", "M4.5 4.5l7 7m0-7l-7 7"],
  severe: ["bad", "M4.5 4.5l7 7m0-7l-7 7"],
  warn: ["care", "M8 3.8v5M8 11.6v.6"],
  moderate: ["care", "M8 3.8v5M8 11.6v.6"],
  info: ["quiet", "M8 7.2v5M8 3.8v.6"],
  pass: ["good", "M4.2 8.4l2.6 2.6 5-5.6"],
  none: ["good", "M4.2 8.4l2.6 2.6 5-5.6"],
  skip: ["quiet", "M4.5 8h7"],
};

/** Status is a shape and a word as well as a colour. */
export function Mark({ of }: { of: Severity | DriftLevel }) {
  const [tone, path] = MARKS[of]!;
  return (
    <svg className={`mark ${tone}`} viewBox="0 0 16 16" aria-hidden="true">
      <circle cx="8" cy="8" r="8" />
      <path d={path} />
    </svg>
  );
}

export interface Tip {
  x: number;
  y: number;
  body: ReactNode;
}

export function useTip() {
  const [tip, setTip] = useState<Tip | null>(null);
  const show = useCallback(
    (e: { clientX: number; clientY: number }, body: ReactNode) =>
      setTip({ x: e.clientX, y: e.clientY, body }),
    [],
  );
  const hide = useCallback(() => setTip(null), []);
  const node = tip && (
    <div
      className="tip"
      role="status"
      style={{
        left: Math.min(tip.x + 14, window.innerWidth - 250),
        top: tip.y > window.innerHeight - 110 ? tip.y - 70 : tip.y + 16,
      }}
    >
      {tip.body}
    </div>
  );
  return { show, hide, node };
}

export function FilePicker({
  label,
  hint,
  file,
  onPick,
  big = false,
}: {
  label: string;
  hint?: string;
  file?: File | null;
  onPick: (file: File) => void;
  big?: boolean;
}) {
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <label
      htmlFor={id}
      className={`picker${big ? " big" : ""}${over ? " over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const dropped = e.dataTransfer.files[0];
        if (dropped) onPick(dropped);
      }}
    >
      <input
        ref={input}
        id={id}
        type="file"
        accept=".csv,.tsv,.txt,.json,.jsonl,.ndjson,.parquet,.pq,.gz"
        onChange={(e) => {
          const picked = e.target.files?.[0];
          if (picked) onPick(picked);
          e.target.value = ""; // picking the same file again should run it again
        }}
      />
      <strong>{file ? file.name : label}</strong>
      {hint && <span>{hint}</span>}
    </label>
  );
}

export function Problem({ text }: { text: string }) {
  return (
    <div className="problem" role="alert">
      <Mark of="fail" />
      <pre>{text}</pre>
    </div>
  );
}
