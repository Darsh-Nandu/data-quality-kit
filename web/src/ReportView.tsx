import { useMemo, useState, type ReactNode } from "react";
import { FaultMap } from "./FaultMap";
import { count, fileName, percent, plural, short, when } from "./format";
import type { ColumnProfile, Issue, Report, Severity } from "./types";
import { Mark, useTip } from "./ui";

const RANK: Record<Severity, number> = { fail: 0, warn: 1, info: 2, pass: 3, skip: 4 };
const GROUPS: [Severity, string][] = [
  ["fail", "Fix before using this data"],
  ["warn", "Worth a look"],
  ["info", "Good to know"],
];

const worst = (issues: Issue[]): Severity =>
  issues.reduce<Severity>((w, i) => (RANK[i.severity] < RANK[w] ? i.severity : w), "pass");

export function ReportView({ report, aside }: { report: Report; aside?: ReactNode }) {
  const [column, setColumn] = useState<string | null>(null);
  const issues = useMemo(
    () =>
      report.results
        .flatMap((r) => r.issues)
        .sort((a, b) => RANK[a.severity] - RANK[b.severity] || (b.rate ?? 0) - (a.rate ?? 0)),
    [report],
  );
  const shown = column ? issues.filter((i) => i.column === column) : issues;
  const fails = issues.filter((i) => i.severity === "fail").length;
  const warns = issues.filter((i) => i.severity === "warn").length;
  const profile = report.profile.find((p) => p.name === column);
  const name = fileName(report.dataset_source);

  return (
    <>
      <section className="verdict">
        <div>
          <h1>
            {name} {report.gate.passed ? "is ready to use." : "is not ready to use."}
          </h1>
          <p className="lede">
            {fails + warns === 0
              ? "Nothing needs fixing."
              : [
                  fails && `${plural(fails, "problem")} to fix`,
                  warns && `${plural(warns, "thing")} worth a look`,
                ]
                  .filter(Boolean)
                  .join(" and ") + "."}
          </p>
          <p className="facts">
            {plural(report.n_rows, "row")}, {plural(report.n_cols, "column")}
            {report.metadata.created_at && <>, checked {when(report.metadata.created_at)}</>}
            {report.metadata.has_contract ? ", against a contract" : ", without a contract"}
          </p>
          {report.gate.reasons.length > 0 && (
            <p className="facts">Blocked because {report.gate.reasons.join(" and ")}.</p>
          )}
        </div>
        <div className="score">
          <p>
            <b>{Math.round(report.score.overall)}</b> out of 100
          </p>
          <ul>
            {report.results.map((r) => (
              <li key={r.check_name} title={r.description}>
                <Mark of={r.severity} />
                <span>{r.check_name.replace("_", " ")}</span>
                <span className="num">
                  {r.severity === "skip" ? "not needed" : Math.round(r.score * 100)}
                </span>
              </li>
            ))}
          </ul>
          {report.score.capped_from !== null && (
            <p className="note">
              The average is {Math.round(report.score.capped_from)}. A failed check limits the total
              to {Math.round(report.score.overall)}.
            </p>
          )}
        </div>
      </section>

      <FaultMap report={report} selected={column} onSelect={setColumn} />

      <div className={profile || aside ? "split" : undefined}>
        <section className="findings" aria-live="polite">
          <header>
            <h2>{column ? `Findings in ${column}` : "Findings"}</h2>
            {column && (
              <button type="button" className="link" onClick={() => setColumn(null)}>
                Show all columns
              </button>
            )}
          </header>
          {shown.length === 0 && (
            <p className="note">
              {column ? "This column has no findings." : "Every check came back clean."}
            </p>
          )}
          {GROUPS.map(([severity, title]) => {
            const group = shown.filter((i) => i.severity === severity);
            return (
              group.length > 0 && (
                <div key={severity}>
                  <h3>{title}</h3>
                  <ul>
                    {group.map((issue, i) => (
                      <Finding key={i} issue={issue} />
                    ))}
                  </ul>
                </div>
              )
            );
          })}
          {report.waived.length > 0 && !column && (
            <details>
              <summary>{plural(report.waived.length, "finding")} accepted in the contract</summary>
              <ul>
                {report.waived.map((issue, i) => (
                  <Finding key={i} issue={issue} />
                ))}
              </ul>
            </details>
          )}
        </section>
        {(profile || aside) && (
          <aside>
            {profile && <ColumnCard profile={profile} hidden={report.metadata.samples_removed} />}
            {aside}
          </aside>
        )}
      </div>

      <ColumnTable report={report} issues={issues} onSelect={setColumn} selected={column} />
    </>
  );
}

function Finding({ issue }: { issue: Issue }) {
  const samples = issue.samples.filter((s) => s.value !== null || issue.kind === "missing");
  return (
    <li className="finding">
      <Mark of={issue.severity} />
      <div>
        <p>{issue.message}</p>
        {issue.fix && <p className="fix">{issue.fix}</p>}
        {samples.length > 0 && (
          <table className="samples">
            <tbody>
              {samples.slice(0, 5).map((s) => (
                <tr key={s.row}>
                  <th scope="row">row {count(s.row + 1)}</th>
                  <td>{s.value === null ? <em>empty</em> : show(s.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </li>
  );
}

/** Keep spaces visible: they are often the fault. */
function show(value: unknown): string {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  if (text.trim() === "" || text !== text.trim()) return `"${text}"`;
  return text.length > 80 ? `${text.slice(0, 80)}…` : text;
}

export function Histogram({ profile, height = 64 }: { profile: ColumnProfile; height?: number }) {
  const tip = useTip();
  const h = profile.histogram;
  if (!h) return null;
  const top = Math.max(...h.counts, 1);
  const step = (h.hi - h.lo) / h.counts.length;
  const n = h.counts.length;
  return (
    <div className="hist">
      <svg
        viewBox={`0 0 ${n * 10} ${height}`}
        preserveAspectRatio="none"
        style={{ height }}
        role="img"
        aria-label={`Distribution of ${profile.name}, from ${short(h.lo)} to ${short(h.hi)}`}
        onPointerLeave={tip.hide}
      >
        {h.counts.map((c, i) => {
          const tall = c ? Math.max(1.5, (c / top) * (height - 2)) : 0;
          return (
            <g
              key={i}
              onPointerMove={(e) =>
                tip.show(
                  e,
                  <>
                    <b>
                      {short(h.lo + i * step)} to {short(h.lo + (i + 1) * step)}
                    </b>
                    <span>{plural(c, "row")}</span>
                  </>,
                )
              }
            >
              <rect className="hit" x={i * 10} width="10" height={height} />
              <rect className="bar" x={i * 10 + 0.75} width="8.5" y={height - tall} height={tall} />
            </g>
          );
        })}
      </svg>
      {tip.node}
    </div>
  );
}

function ColumnCard({ profile: p, hidden }: { profile: ColumnProfile; hidden?: boolean }) {
  return (
    <section className="card">
      <h2 className="mono">{p.name}</h2>
      <p className="note">
        {p.dtype}
        {p.role !== "feature" && p.role !== "unknown" && `, used as ${p.role}`}
      </p>
      <Histogram profile={p} height={84} />
      {p.histogram && (
        <div className="ends">
          <span>{short(p.histogram.lo)}</span>
          <span>{short(p.histogram.hi)}</span>
        </div>
      )}
      {p.histogram && p.histogram.outside > 0 && (
        <p className="note">
          {plural(p.histogram.outside, "extreme value")} {p.histogram.outside === 1 ? "lies" : "lie"}{" "}
          outside this range.
        </p>
      )}
      {p.top_values && p.top_values.length > 0 && p.role !== "id" && (
        <ul className="shares">
          {p.top_values.map(([value, share]) => (
            <li key={value}>
              <span title={value}>{show(value)}</span>
              <span className="num">{percent(share)}</span>
              <i style={{ width: `${share * 100}%` }} />
            </li>
          ))}
        </ul>
      )}
      {hidden && !p.histogram && <p className="note">Values were left out of this report.</p>}
      <dl>
        <div>
          <dt>missing</dt>
          <dd>{percent(p.missing_rate)}</dd>
        </div>
        {p.n_unique !== null && (
          <div>
            <dt>different values</dt>
            <dd>{count(p.n_unique)}</dd>
          </div>
        )}
        {Object.entries(p.stats).map(([key, value]) => (
          <div key={key}>
            <dt>{STAT[key] ?? key}</dt>
            <dd>{short(value)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

const STAT: Record<string, string> = {
  min: "lowest",
  max: "highest",
  p25: "25th percentile",
  p75: "75th percentile",
  std: "standard deviation",
};

function ColumnTable({
  report,
  issues,
  selected,
  onSelect,
}: {
  report: Report;
  issues: Issue[];
  selected: string | null;
  onSelect: (column: string | null) => void;
}) {
  return (
    <section className="columns">
      <h2>All columns</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Column</th>
              <th scope="col">Type</th>
              <th scope="col" className="num">
                Missing
              </th>
              <th scope="col" className="num">
                Different values
              </th>
              <th scope="col">Values</th>
              <th scope="col" className="num">
                Findings
              </th>
            </tr>
          </thead>
          <tbody>
            {report.profile.map((p) => {
              const own = issues.filter((i) => i.column === p.name);
              return (
                <tr key={p.name} className={selected === p.name ? "on" : undefined}>
                  <th scope="row">
                    <Mark of={worst(own)} />
                    <button
                      type="button"
                      className="link mono"
                      onClick={() => {
                        onSelect(p.name);
                        document.querySelector(".findings")?.scrollIntoView({ block: "start" });
                      }}
                    >
                      {p.name}
                    </button>
                  </th>
                  <td>
                    {p.dtype}
                    {["id", "label", "text"].includes(p.role) && (
                      <span className="quiet"> ({p.role})</span>
                    )}
                  </td>
                  <td className="num">{percent(p.missing_rate)}</td>
                  <td className="num">{p.n_unique === null ? "" : count(p.n_unique)}</td>
                  <td className="look">
                    {p.histogram ? (
                      <Histogram profile={p} height={24} />
                    ) : p.top_values && p.role !== "id" && p.role !== "text" ? (
                      <span className="quiet">
                        {p.top_values
                          .slice(0, 3)
                          .map(([v]) => show(v))
                          .join(", ")}
                      </span>
                    ) : p.stats.min ? (
                      <span className="quiet">
                        {p.stats.min} to {p.stats.max}
                      </span>
                    ) : null}
                  </td>
                  <td className="num">{own.length || ""}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
