import { useState } from "react";
import { fileName, percent, plural, short } from "./format";
import type { DriftColumn, DriftReport } from "./types";
import { Mark, useTip } from "./ui";

const WORD = { none: "Same", moderate: "Changed a little", severe: "Changed a lot" };

export function DriftView({ report }: { report: DriftReport }) {
  const [all, setAll] = useState(false);
  const before = fileName(report.reference_source);
  const after = fileName(report.current_source);
  const { added, removed, type_changed } = report.schema_diff;
  const changed = report.column_results.filter((c) => c.severity !== "none");
  const same = report.column_results.filter((c) => c.severity === "none");
  const skipped = Object.entries(report.skipped);

  return (
    <>
      <section className="verdict">
        <div>
          <p className="facts">
            {before} ({plural(report.n_ref_rows, "row")}) and {after} (
            {plural(report.n_cur_rows, "row")})
          </p>
          <h1>
            {report.overall_severity === "none"
              ? "The new data still looks the same."
              : report.overall_severity === "moderate"
                ? "The new data looks a little different."
                : "The new data looks different."}
          </h1>
          <p className="lede">
            {changed.length
              ? `${changed.length} of ${plural(report.column_results.length, "compared column")} changed.`
              : `None of the ${plural(report.column_results.length, "compared column")} changed.`}{" "}
            {report.passed
              ? "Nothing here suggests that a model needs new training."
              : "A model trained on the old data may give worse answers on the new data."}
          </p>
        </div>
      </section>

      {(added.length > 0 || removed.length > 0 || Object.keys(type_changed).length > 0) && (
        <section className="findings">
          <h2>Changes to the columns themselves</h2>
          <ul>
            {removed.map((c) => (
              <li className="finding" key={c}>
                <Mark of="fail" />
                <p>
                  <code>{c}</code> is gone.
                </p>
              </li>
            ))}
            {Object.entries(type_changed).map(([c, t]) => (
              <li className="finding" key={c}>
                <Mark of="fail" />
                <p>
                  <code>{c}</code> changed from {t.from} to {t.to}.
                </p>
              </li>
            ))}
            {added.map((c) => (
              <li className="finding" key={c}>
                <Mark of="info" />
                <p>
                  <code>{c}</code> is new.
                </p>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="drift">
        <header>
          <h2>{changed.length ? "What changed" : "The columns we compared"}</h2>
          <ul className="legend">
            <li>
              <i className="s-ref" />
              {before}
            </li>
            <li>
              <i className="s-cur" />
              {after}
            </li>
          </ul>
        </header>
        <div className="panels">
          {(changed.length && !all ? changed : report.column_results).map((c) => (
            <Panel key={c.column} c={c} names={[before, after]} />
          ))}
        </div>
        {changed.length > 0 && same.length > 0 && (
          <button type="button" className="link" onClick={() => setAll(!all)}>
            {all ? "Hide unchanged columns" : `Show ${plural(same.length, "unchanged column")}`}
          </button>
        )}
        {skipped.length > 0 && (
          <p className="note">
            Not compared: {skipped.map(([c, why]) => `${c} (${why})`).join(", ")}.
          </p>
        )}
      </section>
    </>
  );
}

function Panel({ c, names }: { c: DriftColumn; names: [string, string] }) {
  const size = c.psi ?? c.js_distance;
  return (
    <article className="panel">
      <header>
        <h3 className="mono">{c.column}</h3>
        <span className="level">
          <Mark of={c.severity} />
          {WORD[c.severity]}
        </span>
      </header>
      {c.reasons.map((r) => (
        <p key={r}>{r[0]!.toUpperCase() + r.slice(1)}.</p>
      ))}
      {c.plot?.kind === "histogram" && <Shapes c={c} names={names} />}
      {c.plot?.kind === "categories" && <Pairs c={c} names={names} />}
      <p className="note">
        {[
          size !== null && `${c.psi !== null ? "PSI" : "JS distance"} ${size.toFixed(2)}`,
          (c.missing_ref > 0 || c.missing_cur > 0) &&
            `missing ${percent(c.missing_ref)} before, ${percent(c.missing_cur)} after`,
        ]
          .filter(Boolean)
          .join("; ")}
      </p>
    </article>
  );
}

const W = 480;
const H = 120;

function Shapes({ c, names }: { c: DriftColumn; names: [string, string] }) {
  const tip = useTip();
  const [at, setAt] = useState<number | null>(null);
  if (c.plot?.kind !== "histogram") return null;
  const { ref, cur, lo, hi } = c.plot;
  const top = Math.max(...ref, ...cur, 1e-9);
  const w = W / ref.length;
  const y = (v: number) => H - (v / top) * (H - 6);
  // Steps, because these are counts in bins and not a smooth curve.
  const line = (v: number[]) => v.map((p, i) => `${i ? "L" : "M"}${i * w} ${y(p)}H${(i + 1) * w}`).join("");
  const area = (v: number[]) => `${line(v)}V${H}H0Z`;
  const edge = (i: number) => short(lo + ((hi - lo) * i) / ref.length);
  return (
    <div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="shapes"
        role="img"
        aria-label={`${c.column} before and after: ${c.note || "no change"}`}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const i = Math.min(
            ref.length - 1,
            Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * ref.length)),
          );
          setAt(i);
          tip.show(
            e,
            <>
              <b>
                {edge(i)} to {edge(i + 1)}
              </b>
              <span>
                <i className="s-ref" /> {names[0]}: {percent(ref[i]!)}
              </span>
              <span>
                <i className="s-cur" /> {names[1]}: {percent(cur[i]!)}
              </span>
            </>,
          );
        }}
        onPointerLeave={() => {
          setAt(null);
          tip.hide();
        }}
      >
        {at !== null && <rect className="cursor" x={at * w} width={w} height={H} />}
        <path className="a-ref" d={area(ref)} />
        <path className="a-cur" d={area(cur)} />
        <path className="l-ref" d={line(ref)} />
        <path className="l-cur" d={line(cur)} />
        <line className="base" x2={W} y1={H - 0.5} y2={H - 0.5} />
      </svg>
      <div className="ends">
        <span>{short(lo)}</span>
        <span>{short(hi)}</span>
      </div>
      {tip.node}
    </div>
  );
}

function Pairs({ c, names }: { c: DriftColumn; names: [string, string] }) {
  if (c.plot?.kind !== "categories") return null;
  const { names: values, ref, cur } = c.plot;
  const top = Math.max(...ref, ...cur, 1e-9);
  return (
    <table className="pairs">
      <thead className="sr">
        <tr>
          <th>Value</th>
          <th>{names[0]}</th>
          <th>{names[1]}</th>
        </tr>
      </thead>
      <tbody>
        {values.map((value, i) => (
          <tr key={value}>
            <th scope="row" title={value}>
              {value}
            </th>
            {([["s-ref", ref[i]!], ["s-cur", cur[i]!]] as const).map(([tone, share]) => (
              <td key={tone}>
                <i className={tone} style={{ width: `${(share / top) * 70}%` }} />
                <span>{percent(share)}</span>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
