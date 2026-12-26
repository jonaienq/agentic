// Mechanical checks for designUi. Usage: DESIGN_UI_GATE='<json>' node gate.mjs prepare|save|proof|detect
import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, extname, isAbsolute, join, relative } from "node:path";

const MIN_SIDE = 200;
const SOURCE = new Set([".js", ".jsx", ".ts", ".tsx", ".mjs", ".css", ".scss", ".less", ".html", ".vue", ".svelte", ".astro", ".swift", ".kt", ".rs", ".svg"]);
const WEB_SOURCE = new Set([".js", ".jsx", ".ts", ".tsx", ".css", ".scss", ".less", ".html", ".vue", ".svelte", ".astro"]);
const SKIP = new Set(["node_modules", "target", "dist", "build", "coverage"]);

function prepare({ dir }) {
  if (dir) {
    mkdirSync(dir, { recursive: true });
    return { dir };
  }
  const root = mkdtempSync("/tmp/design-ui-");
  mkdirSync(join(root, "before"));
  return { root };
}

function save({ path, content }) {
  writeFileSync(path, JSON.stringify(content, null, 2));
  return { path };
}

/** /tmp and /private/tmp are the same place, so compare real paths, also for files that do not exist yet. */
function real(path) {
  if (existsSync(path)) return realpathSync(path);
  const parent = dirname(path);
  return parent === path ? path : join(real(parent), basename(path));
}

function pngSize(bytes) {
  const isPng = bytes.length > 24 && bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  return isPng ? { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) } : null;
}

function walk(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (out.length > 5000) return out;
    if (entry.name.startsWith(".") || SKIP.has(entry.name)) continue;
    const path = join(dir, entry.name);
    if (entry.isDirectory()) walk(path, out);
    else if (entry.isFile()) out.push(path);
  }
  return out;
}

/** Edited source files inside one scope path. Git leaves out build output that a dev server keeps writing. */
function scopeFiles(path) {
  if (!existsSync(path)) return [];
  if (!statSync(path).isDirectory()) return [path];
  try {
    const listed = execFileSync("git", ["-C", path, "ls-files", "-mo", "--exclude-standard", "-z", "."], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
    return listed.split("\0").filter(Boolean).map((file) => join(path, file));
  } catch {
    return walk(path);
  }
}

function proof({ shots, files, scope }) {
  const problems = [];
  const byHash = new Map();
  let oldest = Infinity;
  for (const shot of shots) {
    if (!existsSync(shot.path)) {
      problems.push(`${shot.id}: no file at ${shot.path}`);
      continue;
    }
    const bytes = readFileSync(shot.path);
    const size = pngSize(bytes);
    if (!size) {
      problems.push(`${shot.id}: not a PNG`);
      continue;
    }
    if (size.width < MIN_SIDE || size.height < MIN_SIDE) problems.push(`${shot.id}: only ${size.width}x${size.height} pixels`);
    const hash = createHash("sha256").update(bytes).digest("hex");
    if (byHash.has(hash)) problems.push(`${shot.id}: identical to ${byHash.get(hash)}`);
    else byHash.set(hash, shot.id);
    oldest = Math.min(oldest, statSync(shot.path).mtimeMs);
  }

  for (const file of files) if (!isAbsolute(file)) problems.push(`changed file is not an absolute path: ${file}`);
  const inScope = (file) => scope.some((path) => !/^\.\.(\/|$)/.test(relative(real(path), real(file))));
  for (const file of files) if (isAbsolute(file) && !inScope(file)) problems.push(`changed file is outside the contract scope: ${file}`);

  if (oldest !== Infinity) {
    const edited = new Set([...files.filter(isAbsolute), ...scope.filter(isAbsolute).flatMap(scopeFiles)].map(real));
    for (const file of edited) {
      if (!SOURCE.has(extname(file)) || !existsSync(file)) continue;
      if (statSync(file).mtimeMs > oldest) problems.push(`edited after the captures: ${file}`);
    }
  }
  return { ok: problems.length === 0, problems: problems.slice(0, 20) };
}

/** Leads only: a missing or broken detector must not stop a design run. */
function detect({ files }) {
  const bin = join(homedir(), ".agents/skills/impeccable/scripts/impeccable");
  const targets = files.filter((file) => WEB_SOURCE.has(extname(file)) && existsSync(file));
  if (!existsSync(bin) || targets.length === 0) return { output: "" };
  const res = spawnSync(bin, ["detect", ...targets], { encoding: "utf8", timeout: 60_000, env: { ...process.env, DO_NOT_TRACK: "1" } });
  return { output: `${res.stdout ?? ""}`.trim().slice(0, 6000) };
}

const commands = { prepare, save, proof, detect };
const command = commands[process.argv[2]];
if (!command) throw new Error(`unknown gate command: ${process.argv[2]}`);
process.stdout.write(JSON.stringify(command(JSON.parse(process.env.DESIGN_UI_GATE ?? "{}"))));
