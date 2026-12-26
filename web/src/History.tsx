import { useEffect, useMemo, useState } from "react";
import type { Engine } from "./engine";
import { count, when } from "./format";
import type { Report, Run } from "./types";
import { Mark, Problem, useTip } from "./ui";

export function History({
  store,
  onOpen,
}: {
  store: NonNullable<Engine["history"]>;
  onOpen: (report: Report) => void;
}) {
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [error, setError] = useState("");
  const [picked, setPicked] = useState<string | null>(null);

  useEffect(() => {
    store.list().then(setRuns, (e: Error) => setError(e.message));
  }, [store]);

  const names = useMemo(() => [...new Set((runs ?? []).map((r) => r.dataset))], [runs]);
  if (error) return <Problem text={error} />;
  if (!runs) return <p className="note">Loading past checks…</p>;
  if (runs.length === 0)
    return (
      <section className="start">
        <h1>No checks yet.</h1>
        <p className="lede">
          Files you check here are listed on this page. To add runs from the command line, use{" "}
          <code>dqk check data.csv --track</code>.
        </p>
      </section>
    );
  const name = picked && names.includes(picked) ? picked : names[0]!;
  const own = runs.filter((r) => r.dataset === name);

  return (
    <section className="history">
      <header>
        <h1>Past checks</h1>
        {names.length > 1 && (
          <label>
            Dataset{" "}
            <select value={name} onChange={(e) => setPicked(e.target.value)}>
              {names.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
        )}
      </header>
      {own.length > 1 && <Trend runs={[...own].reverse()} />}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">{name}</th>
              <th scope="col" className="num">
                Score
              </th>
              <th scope="col" className="num">
                Findings
              </th>
              <th scope="col" className="num">
                Rows
              </th>
              <th>
                <span className="sr">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {own.map((r) => (
              <tr key={r.id}>
                <th scope="row">
                  <Mark of={r.passed ? "pass" : "fail"} />
                  <button
                    type="button"
                    className="link"
                    onClick={() => store.get(r.id).then(onOpen, (e: Error) => setError(e.message))}
                  >
                    {when(r.created_at)}
                  </button>
                  <span className="quiet">{r.passed ? "passed" : "blocked"}</span>
                </th>
                <td className="num">{Math.round(r.score)}</td>
                <td className="num">{r.n_serious}</td>
                <td className="num">{count(r.n_rows)}</td>
                <td className="num">
                  <button
                    type="button"
                    className="link quiet"
                    aria-label={`Delete the run from ${when(r.created_at)}`}
                    onClick={() =>
                      store
                        .remove(r.id)
                        .then(() => setRuns(runs.filter((x) => x.id !== r.id)))
                        .catch((e: Error) => setError(e.message))
                    }
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Trend({ runs }: { runs: Run[] }) {
  const tip = useTip();
  const [w, h, pad] = [960, 150, 14];
  const x = (i: number) => pad + (i * (w - 2 * pad - 34)) / (runs.length - 1) + 26;
  const y = (score: number) => h - pad - (score / 100) * (h - 2 * pad);
  const last = runs.at(-1)!;
  return (
    <figure>
      <figcaption>Score, oldest run to newest</figcaption>
      <svg viewBox={`0 0 ${w} ${h}`} className="trend" onPointerLeave={tip.hide} role="img"
        aria-label={`Score went from ${Math.round(runs[0]!.score)} to ${Math.round(last.score)}`}>
        {[0, 50, 100].map((v) => (
          <g key={v}>
            <line className="grid" x1="34" x2={w} y1={y(v)} y2={y(v)} />
            <text x="26" y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <path className="l-cur" d={runs.map((r, i) => `${i ? "L" : "M"}${x(i)} ${y(r.score)}`).join("")} />
        {runs.map((r, i) => (
          <g
            key={r.id}
            onPointerMove={(e) =>
              tip.show(
                e,
                <>
                  <b>{Math.round(r.score)} out of 100</b>
                  <span>{when(r.created_at)}</span>
                  <span>{r.passed ? "Passed" : "Blocked"}</span>
                </>,
              )
            }
          >
            <circle className="hit" cx={x(i)} cy={y(r.score)} r="14" />
            <circle className="dot" cx={x(i)} cy={y(r.score)} r="4.5" />
          </g>
        ))}
      </svg>
      {tip.node}
    </figure>
  );
}
