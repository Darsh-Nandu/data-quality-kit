import type { DriftReport, Report, Run } from "./types";

/** Told what is happening during a long wait. */
export type Note = (text: string) => void;

/** Whatever runs the checks: the local server, or Python inside this browser tab. */
export interface Engine {
  check(file: File, contract: string, label: string, note: Note): Promise<Report>;
  compare(reference: File, current: File, contract: string, note: Note): Promise<DriftReport>;
  draft(file: File, note: Note): Promise<string>;
  history?: {
    list(): Promise<Run[]>;
    get(id: number): Promise<Report>;
    remove(id: number): Promise<void>;
  };
}

async function call(path: string, fields?: Record<string, string | File>, method = "GET") {
  const init: RequestInit = { method };
  if (fields) {
    const body = new FormData();
    for (const [key, value] of Object.entries(fields)) body.append(key, value);
    Object.assign(init, { method: "POST", body });
  }
  let reply: Response;
  try {
    reply = await fetch(path, init);
  } catch {
    throw new Error("The local app is not answering. Is `dqk ui` still running?");
  }
  if (!reply.ok) {
    const body = (await reply.json().catch(() => null)) as { detail?: unknown } | null;
    throw new Error(typeof body?.detail === "string" ? body.detail : `Error ${reply.status}`);
  }
  return reply;
}

const json = async <T>(reply: Promise<Response>) => (await reply).json() as Promise<T>;

export const serverEngine: Engine = {
  check: (file, contract, label) => json(call("api/check", { file, contract, label })),
  compare: (reference, current, contract) =>
    json(call("api/compare", { reference, current, contract })),
  draft: async (file) => (await call("api/contract", { file })).text(),
  history: {
    list: () => json(call("api/runs")),
    get: (id) => json(call(`api/runs/${id}`)),
    remove: async (id) => void (await call(`api/runs/${id}`, undefined, "DELETE")),
  },
};

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

// Runs in a worker, so that the page stays responsive while Python works.
const WORKER = `
const base = ${JSON.stringify(PYODIDE)};
let ready;
const note = (text) => postMessage({ note: text });
async function start(wheel) {
  note("Getting Python ready. This happens once and takes 10 to 20 seconds.");
  const { loadPyodide } = await import(base + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: base });
  note("Loading the data tools. Almost there.");
  await py.loadPackage(["numpy", "pandas", "pydantic", "pyyaml"]);
  const reply = await fetch(wheel);
  if (!reply.ok) throw new Error("Could not download the dqk package.");
  py.unpackArchive(await reply.arrayBuffer(), "wheel");
  py.runPython("import json\\nfrom dqk import api");
  return py;
}
onmessage = async ({ data: { id, wheel, method, args } }) => {
  try {
    ready ??= start(wheel);
    const py = await ready;
    note("");
    if (args.some((a) => typeof a === "string" && /\\.(parquet|pq)$/i.test(a)))
      await py.loadPackage("pyarrow");
    if (method === "compare") await py.loadPackage("scipy");
    const values = args.map((a) => (typeof a === "string" ? a : py.toPy(a).tobytes()));
    py.globals.set("_args", py.toPy(values));
    const text = await py.runPythonAsync(
      "_out = api." + method + "(*_args)\\n_args = None\\n" +
      "_out if isinstance(_out, str) else json.dumps(_out, default=str)");
    postMessage({ id, ok: true, text });
  } catch (error) {
    if (!(await Promise.resolve(ready).then(() => true, () => false))) ready = undefined;
    const lines = String(error.message ?? error).trim().split("\\n");
    // Python tracebacks end with "module.ErrorName: message", and the message may span lines.
    const start = lines.findLastIndex((l) => /^[\\w.]*(Error|Exception): /.test(l));
    const text = start < 0 ? lines.join("\\n") : lines.slice(start).join("\\n").replace(/^[\\w.]*: /, "");
    postMessage({ id, ok: false, text });
  }
};
`;

export function browserEngine(wheel: string): Engine {
  const url = new URL(wheel, location.href).href;
  let worker: Worker | undefined;
  let next = 0;
  const waiting = new Map<number, (reply: { ok: boolean; text: string }) => void>();

  let tell: Note = () => {};

  function run(note: Note, method: string, ...args: (string | ArrayBuffer)[]): Promise<string> {
    tell = note;
    if (!worker) {
      const code = URL.createObjectURL(new Blob([WORKER], { type: "text/javascript" }));
      worker = new Worker(code, { type: "module" });
      worker.onmessage = ({ data }) => {
        if ("note" in data) return tell(data.note);
        waiting.get(data.id)?.(data);
        waiting.delete(data.id);
      };
    }
    const id = next++;
    worker.postMessage({ id, wheel: url, method, args });
    return new Promise((resolve, reject) =>
      waiting.set(id, ({ ok, text }) => (ok ? resolve(text) : reject(new Error(text)))),
    );
  }

  return {
    check: async (file, contract, label, note) =>
      JSON.parse(await run(note, "check", file.name, await file.arrayBuffer(), contract, label)),
    compare: async (a, b, contract, note) => {
      const [old, now] = await Promise.all([a.arrayBuffer(), b.arrayBuffer()]);
      return JSON.parse(await run(note, "compare", a.name, old, b.name, now, contract));
    },
    draft: async (file, note) =>
      run(note, "draft_contract", file.name, await file.arrayBuffer()),
  };
}
