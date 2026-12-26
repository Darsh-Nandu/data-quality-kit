import { useState } from "react";
import { count, plural } from "./format";
import type { FaultKind, Lanes, Report } from "./types";
import { useTip } from "./ui";

export const KINDS: [FaultKind, string][] = [
  ["missing", "Missing"],
  ["invalid", "Invalid"],
  ["duplicate", "Repeated"],
  ["outlier", "Extreme"],
];

const LANE = 26;
const FOLD_AT = 14;

const total = (lanes: Lanes | undefined) =>
  Object.values(lanes ?? {}).reduce((sum, bins) => sum + bins.reduce((a, b) => a + b, 0), 0);

/** Every column is a lane and the file runs left to right, so a bad import shows up as a block. */
export function FaultMap({
  report,
  selected,
  onSelect,
}: {
  report: Report;
  selected: string | null;
  onSelect: (column: string | null) => void;
}) {
  const map = report.fault_map;
  const tip = useTip();
  const [open, setOpen] = useState(false);
  if (!map || map.n_rows === 0) return null;

  const names = report.profile.map((p) => p.name);
  const faulty = names.filter((n) => total(map.columns[n]) > 0);
  const folded = names.length > FOLD_AT && !open;
  const shown = folded ? faulty : names;
  const wholeRows = total(map.rows) > 0;
  const used = KINDS.filter(([k]) =>
    [map.rows, ...Object.values(map.columns)].some((lanes) => lanes[k]?.some((n) => n > 0)),
  );

  function cells(lanes: Lanes, name: string) {
    const kinds = KINDS.filter(([k]) => lanes[k]?.some((n) => n > 0));
    const height = (LANE - 8) / Math.max(1, kinds.length);
    return kinds.flatMap(([kind, word], lane) =>
      lanes[kind]!.map((hits, i) => {
        if (!hits) return null;
        const from = map!.edges[i]!;
        const to = map!.edges[i + 1]!;
        const share = hits / (to - from);
        return (
          <rect
            key={`${kind}${i}`}
            className={`k-${kind}`}
            x={from}
            width={to - from}
            y={4 + lane * height}
            height={height - (kinds.length > 1 ? 1 : 0)}
            opacity={0.3 + 0.7 * Math.sqrt(share)}
            onPointerMove={(e) =>
              tip.show(
                e,
                <>
                  <b>{name}</b>
                  <span>
                    Rows {count(from + 1)} to {count(to)}
                  </span>
                  <span>
                    {count(hits)} of {count(to - from)}: {word.toLowerCase()}
                  </span>
                </>,
              )
            }
          />
        );
      }),
    );
  }

  const strip = (lanes: Lanes, name: string) => (
    <svg
      viewBox={`0 0 ${map.n_rows} ${LANE}`}
      preserveAspectRatio="none"
      aria-hidden="true"
      onPointerLeave={tip.hide}
    >
      <rect className="lane" width={map.n_rows} y="4" height={LANE - 8} />
      {cells(lanes, name)}
    </svg>
  );

  return (
    <section className="map" aria-labelledby="map-title">
      <header>
        <h2 id="map-title">Where the problems are</h2>
        <ul className="legend">
          {used.map(([kind, word]) => (
            <li key={kind}>
              <i className={`k-${kind}`} />
              {word}
            </li>
          ))}
        </ul>
      </header>
      <p className="note">
        {used.length === 0
          ? "Each line is a column of your file. A problem would show up as a coloured mark."
          : "Each line is a column of your file, from the first row on the left to the last on the right. Select a line to see what is wrong."}
      </p>
      <div className="lanes">
        {wholeRows && (
          <div className="lane-row">
            <span className="lane-name quiet">whole rows</span>
            {strip(map.rows, "Whole rows")}
          </div>
        )}
        {shown.map((name) => (
          <button
            key={name}
            type="button"
            className="lane-row"
            aria-pressed={selected === name}
            title={name}
            onClick={() => onSelect(selected === name ? null : name)}
          >
            <span className="lane-name">{name}</span>
            {strip(map.columns[name] ?? {}, name)}
          </button>
        ))}
        <div className="lane-row axis" aria-hidden="true">
          <span />
          <div>
            <span>first row</span>
            <span>{count(map.n_rows)}</span>
          </div>
        </div>
      </div>
      {names.length > FOLD_AT && names.length > faulty.length && (
        <button type="button" className="link" onClick={() => setOpen(!open)}>
          {folded ? `Show ${plural(names.length - faulty.length, "clean column")}` : "Hide clean columns"}
        </button>
      )}
      {tip.node}
    </section>
  );
}
