import { useMemo, useRef, useState, type ReactNode } from "react";
import { FaultMap } from "./FaultMap";
import { count, fileName, percent, plural, short } from "./format";
import type { ColumnProfile, Issue, Report, Severity } from "./types";
import { Mark, useTip } from "./ui";

const RANK: Record<Severity, number> = { fail: 0, warn: 1, info: 2, pass: 3, skip: 4 };
const GROUPS: [Severity, string][] = [
  ["fail", "Fix first"],
  ["warn", "Worth a look"],
  ["info", "Good to know"],
];

const worst = (issues: Issue[]): Severity =>
  issues.reduce<Severity>((w, i) => (RANK[i.severity] < RANK[w] ? i.severity : w), "pass");

/** Names for people who have not read the docs. */
const CHECKS: Record<string, string> = {
  completeness: "Missing values",
  validity: "Wrong values",
  consistency: "Consistency",
  uniqueness: "Repeats",
  distribution: "Unusual values",
  text_quality: "Texts",
  label_quality: "Labels",
};

type Tab = "problems" | "columns" | "rules";

export function ReportView({
  report,
  before,
  rules,
  onAccept,
}: {
  report: Report;
  before?: number;
  rules?: ReactNode;
  onAccept?: (issue: Issue) => void;
}) {
  const [column, setColumn] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("problems");
  const findings = useRef<HTMLElement>(null);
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
  const score = Math.round(report.score.overall);

  const select = (name: string | null) => {
    setColumn(name);
    setTab("problems");
    // The list is often below the fold, so show that something happened.
    if (name)
      requestAnimationFrame(() =>
        findings.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
      );
  };

  const tabs: [Tab, string][] = [
    ["problems", fails + warns ? `Problems (${fails + warns})` : "Problems"],
    ["columns", `Columns (${report.n_cols})`],
  ];
  if (rules) tabs.push(["rules", "Rules"]);

  return (
    <>
      <section className="verdict">
        <div>
          <p className="facts">
            {fileName(report.dataset_source)}: {plural(report.n_rows, "row")},{" "}
            {plural(report.n_cols, "column")}
          </p>
          <h1>
            {!report.gate.passed
              ? "Not ready to use."
              : fails + warns
                ? score < 80
                  ? "Check this before you use it."
                  : "Ready to use, with a few things to check."
                : "Ready to use."}
          </h1>
          <p className="lede">
            {summary(fails, warns)}
            {report.n_rows_affected > 0 &&
              ` ${report.n_rows_affected.toLocaleString("en")} of ${plural(report.n_rows, "row")} ${report.n_rows_affected === 1 ? "is" : "are"} affected.`}
          </p>
          {before !== undefined && Math.round(before) !== score && (
            <p className="facts">The score was {Math.round(before)} with your earlier rules.</p>
          )}
          {!fails && !report.gate.passed && (
            <p className="facts">Blocked because {report.gate.reasons.join(" and ")}.</p>
          )}
        </div>
        <p className="score">
          <b>{score}</b> out of 100
        </p>
        <ul className="checks">
          {report.results.map((r) => (
            <li key={r.check_name} title={r.description}>
              <Mark of={r.severity} />
              <span>{CHECKS[r.check_name] ?? r.check_name.replaceAll("_", " ")}</span>
              <b>{r.severity === "skip" ? "none here" : Math.round(r.score * 100)}</b>
            </li>
          ))}
        </ul>
        <p className="note">
          100 means no problems. Below 60 means there is something to fix. The score falls with every
          problem, and falls further when a problem touches more rows.
        </p>
      </section>

      <div className="tabs" role="tablist">
        {tabs.map(([key, word]) => (
          <button
            key={key}
            type="button"
            role="tab"
            id={`tab-${key}`}
            aria-selected={tab === key}
            aria-controls="panel"
            onClick={() => setTab(key)}
          >
            {word}
          </button>
        ))}
      </div>

      <div id="panel" role="tabpanel" aria-labelledby={`tab-${tab}`} className="panel-body">
        {tab === "problems" && (
          <>
            <FaultMap report={report} selected={column} onSelect={select} />
            <div className={profile ? "split" : undefined}>
              <section className="findings" ref={findings}>
                <header>
                  <h2>{column ? `Problems in ${column}` : "What we found"}</h2>
                  {column && (
                    <button type="button" className="link" onClick={() => setColumn(null)}>
                      Show all columns
                    </button>
                  )}
                </header>
                {shown.length === 0 && (
                  <p className="note">
                    {column ? "Nothing is wrong with this column." : "Every check came back clean."}
                  </p>
                )}
                {GROUPS.map(([severity, title], g) => {
                  const group = shown.filter((i) => i.severity === severity);
                  const first = GROUPS.slice(0, g).every(([s]) => !shown.some((i) => i.severity === s));
                  return (
                    group.length > 0 && (
                      <div key={severity}>
                        <h3>
                          {title} ({group.length})
                        </h3>
                        <ul>
                          {group.map((issue, i) => (
                            <Finding
                              key={`${issue.column}${issue.code}${i}`}
                              issue={issue}
                              open={column !== null || (first && i === 0)}
                              onAccept={severity === "info" ? undefined : onAccept}
                            />
                          ))}
                        </ul>
                      </div>
                    )
                  );
                })}
                {report.waived.length > 0 && !column && (
                  <div>
                    <h3>Accepted by you ({report.waived.length})</h3>
                    <ul>
                      {report.waived.map((issue, i) => (
                        <Finding key={i} issue={{ ...issue, severity: "skip" }} />
                      ))}
                    </ul>
                  </div>
                )}
                {rules && !column && (
                  <p className="hint">
                    Do you know more about this data, such as which values are allowed?{" "}
                    <button type="button" className="link" onClick={() => setTab("rules")}>
                      Add your own rules
                    </button>
                  </p>
                )}
              </section>
              {profile && (
                <aside>
                  <ColumnCard profile={profile} hidden={report.metadata.samples_removed} />
                </aside>
              )}
            </div>
          </>
        )}
        {tab === "columns" && <ColumnTable report={report} issues={issues} onSelect={select} />}
        {tab === "rules" && rules}
      </div>
    </>
  );
}

function summary(fails: number, warns: number): string {
  if (fails && warns)
    return `Fix ${plural(fails, "problem")} first. ${warns === 1 ? "One more is" : `${warns} more are`} worth a look.`;
  if (fails) return `Fix ${plural(fails, "problem")} first.`;
  if (warns) return `Nothing serious. ${warns === 1 ? "One thing is" : `${warns} things are`} worth a look.`;
  return "Nothing needs fixing.";
}

function Finding({
  issue,
  open = false,
  onAccept,
}: {
  issue: Issue;
  open?: boolean;
  onAccept?: (issue: Issue) => void;
}) {
  const samples = issue.samples.filter((s) => s.value !== null || issue.kind === "missing");
  return (
    <li>
      <details className="finding" open={open}>
        <summary>
          <Mark of={issue.severity} />
          <span>{issue.message}</span>
        </summary>
        <div>
          {issue.fix && (
            <p>
              <b>What to do:</b> {issue.fix}
            </p>
          )}
          {samples.length > 0 && (
            <table className="samples">
              <caption>Examples</caption>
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
          {onAccept && (
            <button type="button" className="link quiet" onClick={() => onAccept(issue)}>
              This is fine, stop counting it
            </button>
          )}
        </div>
      </details>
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
        {TYPE[p.dtype] ?? p.dtype}
        {ROLE[p.role] && `, ${ROLE[p.role]}`}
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

const TYPE: Record<string, string> = {
  integer: "whole number",
  float: "number",
  string: "text",
  boolean: "yes or no",
  datetime: "date",
  embedding: "list",
  unknown: "empty",
};
const ROLE: Record<string, string> = { id: "ID", label: "the label", text: "free text" };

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
  onSelect,
}: {
  report: Report;
  issues: Issue[];
  onSelect: (column: string | null) => void;
}) {
  return (
    <section className="columns">
      <p className="note">Select a column to see its values and problems.</p>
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
                Problems
              </th>
            </tr>
          </thead>
          <tbody>
            {report.profile.map((p) => {
              const own = issues.filter((i) => i.column === p.name);
              return (
                <tr key={p.name}>
                  <th scope="row">
                    <Mark of={worst(own)} />
                    <button
                      type="button"
                      className="link mono"
                      onClick={() => onSelect(p.name)}
                    >
                      {p.name}
                    </button>
                  </th>
                  <td>
                    {TYPE[p.dtype] ?? p.dtype}
                    {ROLE[p.role] && <span className="quiet">, {ROLE[p.role]}</span>}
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
                  <td className="num">{own.filter((i) => i.severity !== "info").length || ""}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
