import { useEffect, useMemo, useRef, useState } from "react";
import { DriftView } from "./DriftView";
import { browserEngine, serverEngine, type Engine } from "./engine";
import { History } from "./History";
import { ReportView } from "./ReportView";
import type { Boot, DriftReport, Report } from "./types";
import { FilePicker, Problem } from "./ui";

type Page = "check" | "drift" | "history";
const PAGES: Record<Page, string> = { check: "Check", drift: "Drift", history: "Past runs" };
const REPO = "https://github.com/Darsh-Nandu/data-quality-kit";

export function App({ boot }: { boot: Boot }) {
  const engine = useMemo<Engine | null>(
    () =>
      boot.mode === "server"
        ? serverEngine
        : boot.mode === "demo" && boot.wheel
          ? browserEngine(boot.wheel)
          : null,
    [boot],
  );
  if (!engine)
    return (
      <Shell>
        {boot.report && <ReportView report={boot.report} />}
        {boot.drift && <DriftView report={boot.drift} />}
        {!boot.report && !boot.drift && <p className="lede">This page has no report in it.</p>}
      </Shell>
    );
  return <Workspace engine={engine} boot={boot} />;
}

function Shell({ nav, children }: { nav?: React.ReactNode; children: React.ReactNode }) {
  return (
    <>
      <header className="top">
        <a className="brand" href={REPO}>
          <svg viewBox="0 0 20 16" aria-hidden="true">
            <path d="M0 2h20M0 8h7M14 8h6M0 14h20" />
            <path className="hot" d="M7 8h7" />
          </svg>
          DataQualityKit
        </a>
        {nav}
        <Theme />
      </header>
      <main>{children}</main>
    </>
  );
}

function Theme() {
  const system = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  const [theme, setTheme] = useState<string>(system);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const other = theme === "dark" ? "light" : "dark";
  return (
    <button type="button" className="link quiet theme" onClick={() => setTheme(other)}>
      {other === "dark" ? "Dark" : "Light"} mode
    </button>
  );
}

/** Runs one job at a time and says what it is doing while the reader waits. */
function useJob() {
  const [doing, setDoing] = useState("");
  const [error, setError] = useState("");
  const latest = useRef(0);
  async function run<T>(what: string, job: () => Promise<T>, done: (value: T) => void) {
    const id = ++latest.current;
    setDoing(what);
    setError("");
    try {
      const value = await job();
      if (id === latest.current) done(value);
    } catch (e) {
      if (id === latest.current) setError((e as Error).message);
    } finally {
      if (id === latest.current) setDoing("");
    }
  }
  return { doing, error, run };
}

async function fetchFile(url: string): Promise<File> {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`Could not download ${url}.`);
  return new File([await reply.blob()], url.split("/").pop()!);
}

function Workspace({ engine, boot }: { engine: Engine; boot: Boot }) {
  const [page, setPage] = useState<Page>("check");
  const [report, setReport] = useState<Report | null>(boot.report ?? null);
  const [drift, setDrift] = useState<DriftReport | null>(boot.drift ?? null);
  const [file, setFile] = useState<File | null>(null);
  const [contract, setContract] = useState(boot.contract ?? "");
  const [pair, setPair] = useState<[File | null, File | null]>([null, null]);
  const check = useJob();
  const compare = useJob();
  const demo = boot.mode === "demo";
  const pages = (Object.keys(PAGES) as Page[]).filter((p) => p !== "history" || engine.history);
  const firstRun = demo ? " The first run downloads Python and takes a little longer." : "";

  const runCheck = (f: File, rules: string) => {
    setFile(f);
    check.run(`Checking ${f.name}.${firstRun}`, () => engine.check(f, rules, ""), setReport);
  };
  // The example has not been downloaded until someone wants to run it again.
  const current = async () => {
    if (file) return file;
    const example = await fetchFile(boot.files!.train);
    setFile(example);
    return example;
  };
  const runCompare = (next: [File | null, File | null]) => {
    setPair(next);
    const [a, b] = next;
    if (a && b)
      compare.run(`Comparing the two files.${firstRun}`, () => engine.compare(a, b, ""), setDrift);
  };

  const nav = (
    <nav>
      {pages.map((p) => (
        <button
          key={p}
          type="button"
          aria-current={p === page ? "page" : undefined}
          onClick={() => setPage(p)}
        >
          {PAGES[p]}
        </button>
      ))}
    </nav>
  );

  return (
    <Shell nav={nav}>
      {page === "check" && (
        <>
          {report ? (
            <>
              <div className="bar">
                <FilePicker
                  label="Check another file"
                  onPick={(f) => {
                    // Rules written for one file rarely fit the next one.
                    setContract("");
                    runCheck(f, "");
                  }}
                />
                {demo && !file && (
                  <p className="note">
                    This is an example file with planted faults. Files you add stay in this tab and
                    are never uploaded.
                  </p>
                )}
              </div>
              {(file || boot.files) && (
                <details className="rules">
                  <summary>{contract.trim() ? "Edit the contract" : "Add a contract"}</summary>
                  <p className="note">
                    A contract lists what each column has to look like. Change a rule and check
                    again to see the effect.
                  </p>
                  <textarea
                    aria-label="Contract in YAML"
                    spellCheck={false}
                    rows={Math.min(24, Math.max(8, contract.split("\n").length + 1))}
                    value={contract}
                    onChange={(e) => setContract(e.target.value)}
                  />
                  <div className="actions">
                    <button
                      type="button"
                      className="primary"
                      disabled={!!check.doing}
                      onClick={() =>
                        check.run(
                          `Checking again.${firstRun}`,
                          async () => engine.check(await current(), contract, ""),
                          setReport,
                        )
                      }
                    >
                      Check again
                    </button>
                    <button
                      type="button"
                      disabled={!!check.doing}
                      onClick={() =>
                        check.run(
                          `Reading the file.${firstRun}`,
                          async () => engine.draft(await current()),
                          setContract,
                        )
                      }
                    >
                      Draft rules from this file
                    </button>
                    <button
                      type="button"
                      disabled={!contract.trim()}
                      onClick={() => download("dqk.yaml", contract)}
                    >
                      Download dqk.yaml
                    </button>
                  </div>
                </details>
              )}
            </>
          ) : (
            <section className="start">
              <h1>Find out what is wrong with your data before your model does.</h1>
              <FilePicker
                big
                label="Drop a file here, or choose one"
                hint="CSV, TSV, JSON or Parquet. It is checked on this computer."
                onPick={(f) => runCheck(f, contract)}
              />
            </section>
          )}
          <Status job={check} />
          {report && <ReportView key={report.metadata.created_at} report={report} />}
        </>
      )}
      {page === "drift" && (
        <>
          {!drift && (
            <section className="start">
              <h1>See if new data still looks like the data you trained on.</h1>
            </section>
          )}
          <div className={drift ? "bar" : "two"}>
            <FilePicker
              big={!drift}
              label="Training data"
              hint="The file the model learned from"
              file={pair[0]}
              onPick={(f) => runCompare([f, pair[1]])}
            />
            <FilePicker
              big={!drift}
              label="New data"
              hint="A recent batch"
              file={pair[1]}
              onPick={(f) => runCompare([pair[0], f])}
            />
          </div>
          <Status job={compare} />
          {drift && <DriftView report={drift} />}
        </>
      )}
      {page === "history" && engine.history && (
        <History
          store={engine.history}
          onOpen={(r) => {
            setReport(r);
            setFile(null);
            setPage("check");
          }}
        />
      )}
    </Shell>
  );
}

function Status({ job }: { job: { doing: string; error: string } }) {
  if (job.error) return <Problem text={job.error} />;
  return (
    <p className="status" role="status" hidden={!job.doing}>
      <i />
      {job.doing}
    </p>
  );
}

function download(name: string, text: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/yaml" }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}
