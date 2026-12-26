import "@fontsource-variable/familjen-grotesk/wght.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./style.css";
import type { Boot } from "./types";

const text = document.getElementById("dqk-boot")?.textContent ?? "null";
const boot = (JSON.parse(text) as Boot | null) ?? { mode: import.meta.env.DEV ? "server" : undefined };
const name = boot.report?.dataset_source ?? boot.drift?.current_source;
if (name && !boot.mode) document.title = `${name.split(/[\\/]/).pop()} · DataQualityKit`;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App boot={boot} />
  </StrictMode>,
);
