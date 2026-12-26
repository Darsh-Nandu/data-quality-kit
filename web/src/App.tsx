import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { DriftView } from "./DriftView";
import { browserEngine, serverEngine, type Engine } from "./engine";
import { History } from "./History";
import { accept, download, Rules } from "./Rules";
import { ReportView } from "./ReportView";
import { StartCheck, StartCompare } from "./Start";
import type { Boot, DriftReport, Issue, Pair, Report, Sample } from "./types";
import { FilePicker, Problem } from "./ui";

const REPO = "https://github.com/Darsh-Nandu/data-quality-kit";
const SLOT = /(<script id="dqk-boot" type="application\/json">)[\s\S]*?(<\/script>)/;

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

function Shell({ nav, children }: { nav?: ReactNode; children: ReactNode }) {
  return (
    <>
      <header className="top">
        <a className="brand" href={nav ? "#/" : REPO}>
          <svg viewBox="0 0 20 16" aria-hidden="true">
            <path d="M0 2h20M0 8h7M14 8h6M0 14h20" />
            <path className="hot" d="M7 8h7" />
          </svg>
          DataQualityKit
        </a>
        {nav}
        <span className="end">
          {nav && <a href={REPO}>GitHub</a>}
          <Theme />
        </span>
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
    <button type="button" className="link quiet" onClick={() => setTheme(other)}>
      {other === "dark" ? "Dark" : "Light"} mode
    </button>
  );
}

/** The address says what is open, so that the back button works and samples can be linked to. */
function useRoute(): [string[], (path: string) => void] {
  const read = () => location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const follow = () => {
      setRoute(read());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  return [route, (path) => (location.hash = `#/${path}`)];
}

interface Job {
  doing: string;
  error: string;
}

/** Runs one job at a time. A newer one replaces the answer of an older one. */
function useJob() {
  const [job, setJob] = useState<Job>({ doing: "", error: "" });
  const latest = useRef(0);
  async function run<T>(what: string, work: () => Promise<T>, done: (value: T) => void) {
    const id = ++latest.current;
    setJob({ doing: what, error: "" });
    try {
      const value = await work();
      if (id !== latest.current) return;
      done(value);
      setJob({ doing: "", error: "" });
    } catch (e) {
      if (id === latest.current) setJob({ doing: "", error: (e as Error).message });
    }
  }
  const stop = () => {
    latest.current++;
    setJob({ doing: "", error: "" });
  };
  return { ...job, run, stop };
}

async function get(url: string): Promise<Response> {
  const reply = await fetch(url).catch(() => null);
  if (!reply?.ok) throw new Error("Could not load the sample. Check your connection and try again.");
  return reply;
}
const getFile = async (name: string) =>
  new File([await (await get(`samples/${name}`)).blob()], name, { type: "text/csv" });

/** The file on screen, whether it came from a sample, from disk or from the history. */
interface Subject {
  report: Report;
  file: (() => Promise<File>) | null;
  sample?: Sample;
  /** Score before the rules were changed. */
  before?: number;
}

function Workspace({ engine, boot }: { engine: Engine; boot: Boot }) {
  const [route, go] = useRoute();
  const [subject, setSubject] = useState<Subject | null>(null);
  const [rules, setRules] = useState("");
  const [checkedRules, setCheckedRules] = useState("");
  const [drift, setDrift] = useState<{ report: DriftReport; pair?: Pair } | null>(null);
  const [files, setFiles] = useState<[File | null, File | null]>([null, null]);
  const [note, setNote] = useState("");
  const job = useJob();
  const samples = boot.samples ?? [];
  const pairs = boot.pairs ?? [];
  const demo = boot.mode === "demo";
  const privacy = demo
    ? "Your file stays in this browser tab. It is not uploaded."
    : "Your file is checked on this computer.";

  const page = route[0] ?? "";
  const id = route[1];

  // Opening a link to a sample loads it, and so does going back to one.
  useEffect(() => {
    job.stop();
    if (page === "sample") {
      const sample = samples.find((s) => s.id === id);
      if (!sample) return go("");
      if (subject?.sample?.id === id) return;
      job.run(
        `Opening ${sample.file}`,
        async () => (await get(`samples/${sample.id}.json`)).json() as Promise<Report>,
        (report) => {
          setRules(sample.rules);
          setCheckedRules(sample.rules);
          setSubject({ report, sample, file: () => getFile(sample.file) });
        },
      );
    } else if (page === "compare" && id && id !== "files") {
      const pair = pairs.find((p) => p.id === id);
      if (!pair) return go("compare");
      if (drift?.pair?.id === id) return;
      job.run(
        "Opening the sample",
        async () => (await get(`samples/${pair.id}.json`)).json() as Promise<DriftReport>,
        (report) => setDrift({ report, pair }),
      );
    } else if ((page === "file" && !subject) || (id === "files" && !drift)) {
      go(page === "file" ? "" : "compare"); // the page was reloaded, and files are not kept
    }
  }, [page, id]);

  const openFile = (file: File) =>
    job.run(
      `Checking ${file.name}`,
      () => engine.check(file, "", "", setNote),
      (report) => {
        setRules("");
        setCheckedRules("");
        setSubject({ report, file: async () => file });
        go("file");
      },
    );

  const checkAgain = (text: string) => {
    const { report, file } = subject!;
    job.run(
      `Checking ${report.dataset_source} again`,
      async () => engine.check(await file!(), text, "", setNote),
      (next) => {
        setRules(text);
        setCheckedRules(text);
        setSubject({ ...subject!, report: next, before: report.score.overall });
        window.scrollTo({ top: 0 });
      },
    );
  };

  const compare = (next: [File | null, File | null]) => {
    setFiles(next);
    const [a, b] = next;
    if (!a || !b) return;
    job.run(
      "Comparing the two files",
      () => engine.compare(a, b, "", setNote),
      (report) => {
        setDrift({ report });
        setFiles([null, null]);
        go("compare/files");
      },
    );
  };

  const tab = page === "compare" ? "compare" : page === "runs" ? "runs" : "";
  const nav = (
    <nav>
      {(
        [
          ["", "Check a file"],
          ["compare", "Compare two files"],
          ["runs", "Past checks"],
        ] as const
      )
        .filter(([p]) => p !== "runs" || engine.history)
        .map(([p, word]) => (
          <a key={p} href={`#/${p}`} aria-current={p === tab ? "page" : undefined}>
            {word}
          </a>
        ))}
    </nav>
  );

  // A new report starts on its first tab. Its time is no use as a key: two checks can share a second.
  const shown = useRef(new WeakMap<Report, number>());
  const seen = useRef(0);
  if (subject && !shown.current.has(subject.report))
    shown.current.set(subject.report, ++seen.current);

  const showSubject =
    subject && (page === "file" ? !subject.sample : page === "sample" && subject.sample?.id === id);
  const showDrift = drift && page === "compare" && id && (id === "files" ? !drift.pair : drift.pair?.id === id);

  return (
    <Shell nav={nav}>
      {job.error && <Problem text={job.error} />}

      {page === "" && (
        <StartCheck
          samples={samples}
          privacy={privacy}
          onSample={(s) => go(`sample/${s.id}`)}
          onFile={openFile}
        />
      )}

      {showSubject && (
        <>
          <Bar
            back="#/"
            look={subject.sample?.look}
            source={subject.sample?.source}
            file={subject.sample?.file}
            onSave={() => saveReport({ report: subject.report }, subject.report.dataset_source)}
          >
            <FilePicker label="Check your own file" onPick={openFile} />
          </Bar>
          <ReportView
            key={shown.current.get(subject.report)}
            report={subject.report}
            before={subject.before}
            onAccept={
              subject.file && !job.doing
                ? (issue: Issue) => checkAgain(accept(rules, issue.column, issue.code))
                : undefined
            }
            rules={
              subject.file && (
                <Rules
                  text={rules}
                  onChange={setRules}
                  profile={subject.report.profile}
                  busy={!!job.doing}
                  changed={rules !== checkedRules}
                  onRun={() => checkAgain(rules)}
                  onSuggest={() =>
                    job.run(
                      "Reading the file to suggest rules",
                      async () => engine.draft(await subject.file!(), setNote),
                      setRules,
                    )
                  }
                />
              )
            }
          />
        </>
      )}

      {page === "compare" && !id && (
        <StartCompare
          pairs={pairs}
          privacy={privacy.replace("Your file stays", "Your files stay").replace("Your file is", "Your files are").replace("It is", "They are")}
          files={files}
          onPair={(p) => go(`compare/${p.id}`)}
          onFiles={compare}
        />
      )}
      {showDrift && (
        <>
          <Bar
            back="#/compare"
            look={drift.pair?.look}
            onSave={() => saveReport({ drift: drift.report }, "comparison")}
          />
          <DriftView report={drift.report} />
        </>
      )}

      {page === "runs" && engine.history && (
        <History
          store={engine.history}
          onOpen={(report) => {
            setRules("");
            setCheckedRules("");
            setSubject({ report, file: null });
            go("file");
          }}
        />
      )}

      <p className="status" role="status" hidden={!job.doing}>
        <i />
        <span>
          {job.doing}
          {demo && note && <small>{note}</small>}
        </span>
      </p>
    </Shell>
  );
}

function Bar({
  back,
  look,
  source,
  file,
  onSave,
  children,
}: {
  back: string;
  look?: string;
  source?: string;
  file?: string;
  onSave: () => void;
  children?: ReactNode;
}) {
  return (
    <div className="bar">
      <div className="row">
        <a href={back}>← Choose another</a>
        <span className="row">
          {file && (
            <a href={`samples/${file}`} download={file}>
              Download this sample
            </a>
          )}
          <button type="button" className="link" onClick={onSave}>
            Save this report
          </button>
          {children}
        </span>
      </div>
      {look && (
        <p className="look-for">
          <b>{source ? "This is real public data." : "This is made-up sample data."}</b> {look}{" "}
          {source && <a href={source}>Where it comes from</a>}
        </p>
      )}
    </div>
  );
}

/** The page can hold any report, so a saved one is this page with different data in it. */
async function saveReport(data: Pick<Boot, "report" | "drift">, name: string) {
  const page = await (await fetch(location.pathname)).text();
  const json = JSON.stringify(data).replaceAll("<", "\\u003c");
  download(
    `${name.replace(/\.[^.]*$/, "")}-report.html`,
    page.replace(SLOT, (_, open: string, close: string) => open + json + close),
    "text/html",
  );
}
