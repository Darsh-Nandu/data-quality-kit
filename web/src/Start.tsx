import { FilePicker } from "./ui";
import type { Pair, Sample } from "./types";

const KINDS = "CSV, TSV, JSON or Parquet";

export function StartCheck({
  samples,
  privacy,
  onSample,
  onFile,
}: {
  samples: Sample[];
  privacy: string;
  onSample: (sample: Sample) => void;
  onFile: (file: File) => void;
}) {
  return (
    <section className="start">
      <div>
        <h1>Is your data good enough to use?</h1>
        <p className="lede">
          Open a table of data. You get a plain answer, the rows that are at fault and what to do
          about them.
        </p>
      </div>
      <div className="choose">
        <section>
          <h2>Try it with a sample</h2>
          <Cards items={samples.filter((s) => !s.source)} onPick={onSample} />
          <h2>Or with real public data</h2>
          <Cards items={samples.filter((s) => s.source)} onPick={onSample} />
          <p className="note">
            How good is it?{" "}
            <a href="https://github.com/Darsh-Nandu/data-quality-kit#how-well-it-works">
              See the test on real tables with known errors
            </a>
            .
          </p>
        </section>
        <section>
          <h2>Or use your own file</h2>
          <FilePicker big label="Choose a file" hint={`or drop it here. ${KINDS}.`} onPick={onFile} />
          <p className="note">{privacy}</p>
        </section>
      </div>
    </section>
  );
}

export function StartCompare({
  pairs,
  privacy,
  files,
  onPair,
  onFiles,
}: {
  pairs: Pair[];
  privacy: string;
  files: [File | null, File | null];
  onPair: (pair: Pair) => void;
  onFiles: (files: [File | null, File | null]) => void;
}) {
  const [before, after] = files;
  return (
    <section className="start">
      <div>
        <h1>Has your data changed?</h1>
        <p className="lede">
          Compare a new file with an older one. A model trained on the old data can go wrong when
          the new data looks different.
        </p>
      </div>
      <div className="choose">
        <section>
          <h2>Try it with a sample</h2>
          <Cards items={pairs} onPick={onPair} />
        </section>
        <section>
          <h2>Or use your own files</h2>
          <FilePicker
            big
            label="1. Choose the older file"
            hint={before ? "Ready. Choose again to replace it." : "For example, your training data."}
            file={before}
            onPick={(f) => onFiles([f, after])}
          />
          <FilePicker
            big
            label="2. Choose the newer file"
            hint={after ? "Ready. Choose again to replace it." : "For example, last week's data."}
            file={after}
            onPick={(f) => onFiles([before, f])}
          />
          <p className="note">
            {before || after ? "The comparison starts when both files are chosen. " : ""}
            {privacy}
          </p>
        </section>
      </div>
    </section>
  );
}

function Cards<T extends Sample | Pair>({ items, onPick }: { items: T[]; onPick: (item: T) => void }) {
  return (
    <ul className="cards">
      {items.map((item) => (
        <li key={item.id}>
          <button type="button" onClick={() => onPick(item)}>
            <strong>{item.title}</strong>
            <span>{item.about}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}
