import { dump, load } from "js-yaml";
import { useEffect, useMemo, useState } from "react";
import type { ColumnProfile } from "./types";

type Rule = Record<string, unknown>;
interface Contract {
  version?: number;
  columns?: Record<string, Rule | null>;
  gate?: Record<string, unknown>;
  [key: string]: unknown;
}

const TYPES: [string, string][] = [
  ["integer", "whole number"],
  ["float", "number"],
  ["string", "text"],
  ["boolean", "yes or no"],
  ["datetime", "date"],
  ["category", "category"],
];

export function parse(text: string): Contract | null {
  try {
    const value = text.trim() ? load(text) : {};
    return value && typeof value === "object" && !Array.isArray(value) ? (value as Contract) : null;
  } catch {
    return null;
  }
}

const isEmpty = (o: object | null | undefined) => !o || Object.keys(o).length === 0;

export function write(contract: Contract): string {
  const { version, columns, gate, ...rest } = contract;
  const kept = Object.fromEntries(Object.entries(columns ?? {}).filter(([, rule]) => !isEmpty(rule)));
  if (isEmpty(kept) && isEmpty(gate) && isEmpty(rest)) return "";
  // One line per column, the way the command line writes it.
  const lines = [`version: ${version ?? 1}`];
  if (!isEmpty(kept)) {
    lines.push("columns:");
    for (const [name, rule] of Object.entries(kept))
      lines.push(`  ${dump({ [name]: rule }, { flowLevel: 1, lineWidth: -1 }).trimEnd()}`);
  }
  const tail = { ...(isEmpty(gate) ? {} : { gate }), ...rest };
  return `${lines.join("\n")}\n${isEmpty(tail) ? "" : dump(tail, { lineWidth: -1 })}`;
}

/** Accept a finding, so that it no longer counts. */
export function accept(text: string, column: string | null, code: string): string {
  const contract = parse(text) ?? {};
  const ignore = (contract.gate?.ignore as string[] | undefined) ?? [];
  const entry = `${column ?? "*"}.${code}`;
  if (ignore.includes(entry)) return text;
  return write({ ...contract, gate: { ...contract.gate, ignore: [...ignore, entry] } });
}

export function Rules({
  text,
  onChange,
  profile,
  busy,
  changed,
  onRun,
  onSuggest,
}: {
  text: string;
  onChange: (text: string) => void;
  profile: ColumnProfile[];
  busy: boolean;
  changed: boolean;
  onRun: () => void;
  onSuggest: () => void;
}) {
  const contract = useMemo(() => parse(text), [text]);
  const [asText, setAsText] = useState(false);
  const accepted = (contract?.gate?.ignore as string[] | undefined) ?? [];

  function set(column: string, key: string, value: unknown) {
    const next: Contract = structuredClone(contract!);
    const rule: Rule = { ...next.columns?.[column] };
    if (value === undefined || value === "" || value === false) delete rule[key];
    else rule[key] = value;
    next.columns = { ...next.columns, [column]: rule };
    onChange(write(next));
  }
  function setGate(key: string, value: unknown) {
    const gate = { ...contract!.gate };
    if (value === undefined || (Array.isArray(value) && value.length === 0)) delete gate[key];
    else gate[key] = value;
    onChange(write({ ...contract!, gate }));
  }

  return (
    <section className="rules">
      <h2>Tell the checker what you expect</h2>
      <p className="note">
        The general checks cannot know that an age has to be between 18 and 100. Fill in what you
        know, leave the rest empty, and check again.
      </p>
      <div className="actions">
        <button type="button" className="primary" disabled={busy || !changed} onClick={onRun}>
          Check again with these rules
        </button>
        <button type="button" disabled={busy} onClick={onSuggest}>
          Suggest rules from this file
        </button>
        <button type="button" className="link" onClick={() => setAsText(!asText)}>
          {asText ? "Show the form" : "Show as text"}
        </button>
      </div>
      {asText || !contract ? (
        <>
          <p className="note">
            {contract
              ? "Save this as dqk.yaml to use the same rules from the command line."
              : "The form cannot show this, because it is not valid YAML."}
          </p>
          <textarea
            aria-label="Rules as text"
            spellCheck={false}
            rows={Math.min(26, Math.max(10, text.split("\n").length + 1))}
            value={text}
            onChange={(e) => onChange(e.target.value)}
          />
          <button type="button" disabled={!text.trim()} onClick={() => download("dqk.yaml", text)}>
            Download dqk.yaml
          </button>
        </>
      ) : (
        <>
          <div className="scroll">
            <table className="grid">
              <thead>
                <tr>
                  <th scope="col">Column</th>
                  <th scope="col">Must be</th>
                  <th scope="col">Lowest</th>
                  <th scope="col">Highest</th>
                  <th scope="col">Only these values</th>
                  <th scope="col">Empty at most</th>
                  <th scope="col">No repeats</th>
                </tr>
              </thead>
              <tbody>
                {profile.map((p) => {
                  const rule = contract.columns?.[p.name] ?? {};
                  const type = (rule.type as string | undefined) ?? p.dtype;
                  const numeric = type === "integer" || type === "float";
                  const listed = (rule.allowed as unknown[] | undefined) ?? [];
                  const listable = type !== "datetime" && !listed.some((v) => String(v).includes(","));
                  return (
                    <tr key={p.name}>
                      <th scope="row" className="mono">
                        {p.name}
                      </th>
                      <td>
                        <select
                          aria-label={`Type of ${p.name}`}
                          value={(rule.type as string | undefined) ?? ""}
                          onChange={(e) => set(p.name, "type", e.target.value)}
                        >
                          <option value="">anything</option>
                          {TYPES.map(([value, word]) => (
                            <option key={value} value={value}>
                              {word}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>
                        {numeric && (
                          <NumberField
                            label={`Lowest ${p.name}`}
                            value={rule.min as number | undefined}
                            onChange={(v) => set(p.name, "min", v)}
                          />
                        )}
                      </td>
                      <td>
                        {numeric && (
                          <NumberField
                            label={`Highest ${p.name}`}
                            value={rule.max as number | undefined}
                            onChange={(v) => set(p.name, "max", v)}
                          />
                        )}
                      </td>
                      <td>
                        {listable && (
                          <TextField
                            label={`Allowed values of ${p.name}`}
                            value={listed.join(", ")}
                            onCommit={(v) => {
                              const values = v
                                .split(",")
                                .map((x) => x.trim())
                                .filter(Boolean)
                                .map((x) => (numeric && Number.isFinite(Number(x)) ? Number(x) : x));
                              set(p.name, "allowed", values.length ? values : undefined);
                            }}
                          />
                        )}
                      </td>
                      <td>
                        <NumberField
                          label={`Share of ${p.name} that may be empty`}
                          suffix="%"
                          bounds={[0, 100]}
                          value={
                            rule.max_missing === undefined
                              ? undefined
                              : Number(((rule.max_missing as number) * 100).toPrecision(6))
                          }
                          onChange={(v) =>
                            set(p.name, "max_missing", v === undefined ? v : Number((v / 100).toPrecision(6)))
                          }
                        />
                      </td>
                      <td className="tick">
                        <input
                          type="checkbox"
                          aria-label={`${p.name} may not repeat`}
                          checked={rule.unique === true}
                          onChange={(e) => set(p.name, "unique", e.target.checked)}
                        />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <label className="line">
            Also block the file when its score is below{" "}
            <NumberField
              label="Lowest score"
              bounds={[0, 100]}
              value={contract.gate?.min_score as number | undefined}
              onChange={(v) => setGate("min_score", v)}
            />
          </label>
          {accepted.length > 0 && (
            <div>
              <h3>Findings you accepted</h3>
              <ul className="accepted">
                {accepted.map((entry) => (
                  <li key={entry}>
                    <span>{entry.replace("*.", "whole file: ").replace(".", ": ").replaceAll("_", " ")}</span>
                    <button
                      type="button"
                      className="link"
                      onClick={() => setGate("ignore", accepted.filter((x) => x !== entry))}
                    >
                      Count it again
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </section>
  );
}

function NumberField({
  label,
  value,
  onChange,
  suffix,
  bounds,
}: {
  label: string;
  value: number | undefined;
  onChange: (value: number | undefined) => void;
  suffix?: string;
  bounds?: [number, number];
}) {
  const [text, setText] = useState(value === undefined ? "" : String(value));
  // Follow outside changes, but do not rewrite "1." while someone is still typing "1.5".
  useEffect(() => {
    setText((t) => ((t === "" ? undefined : Number(t)) === value ? t : value === undefined ? "" : String(value)));
  }, [value]);
  return (
    <span className="field">
      <input
        type="number"
        placeholder="any"
        step="any"
        min={bounds?.[0]}
        max={bounds?.[1]}
        aria-label={label}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          const n = Number(e.target.value);
          if (e.target.value === "") onChange(undefined);
          else if (Number.isFinite(n) && (!bounds || (n >= bounds[0] && n <= bounds[1]))) onChange(n);
        }}
      />
      {suffix}
    </span>
  );
}

function TextField({
  label,
  value,
  onCommit,
}: {
  label: string;
  value: string;
  onCommit: (value: string) => void;
}) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <input
      type="text"
      className="wide"
      placeholder="any value"
      aria-label={label}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => text !== value && onCommit(text)}
      onKeyDown={(e) => e.key === "Enter" && onCommit(text)}
    />
  );
}

export function download(name: string, text: string, type = "text/yaml") {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}
