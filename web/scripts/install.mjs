// Put the built page where the Python package reads it from.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";

const html = readFileSync("dist/index.html", "utf8");
if (!html.includes('<script id="dqk-boot" type="application/json">null</script>')) {
  throw new Error("The data slot is missing from the built page.");
}
mkdirSync("../dqk/_web", { recursive: true });
writeFileSync("../dqk/_web/app.html", html);
console.log(`dqk/_web/app.html  ${Math.round(html.length / 1024)} kB`);
