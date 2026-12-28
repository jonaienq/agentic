// Pi extension: `/fork-tab [name]` copies this session into a new Herdr tab.
//
// - The original keeps running and is never changed. It works while the agent is busy too:
//   the copy then ends before the tool calls that have no result yet.
// - Without a name, the copy is called "<original> fork", then "<original> fork 2", and so on.
// - The copy starts on its own: links to the original's Antigravity conversation and to its
//   undelivered subagent results are emptied, and a note tells the agent that it is a copy.
//
// Pi's own `/fork` and `/clone` replace the session in the current tab, and an extension cannot
// reuse those names. The `fork-in` package only knows the old terminal Herdr (`HERDR_ENV`).
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { SessionManager, type ExtensionAPI, type ExtensionCommandContext } from "@earendil-works/pi-coding-agent";

const COMMAND = "fork-tab";
const NOTE_TYPE = "herdr-fork";
const MAX_NAME = 40;
const EXEC_TIMEOUT_MS = 8000;
// State that belongs to the original only. Their readers skip an entry with empty data.
const LINKED_ENTRIES = new Set(["antigravity-acp-session", "subagent-notify-pending"]);

interface Entry {
  type: string;
  id: string;
  customType?: string;
  data?: unknown;
  message?: { role?: string; content?: unknown; stopReason?: string; toolCallId?: string };
}

export interface HerdrTab {
  id: string;
  name: string;
  spaceId: string;
  terminals: string[];
}

export function listTabs(payload: unknown): HerdrTab[] {
  const spaces = (payload as { spaces?: unknown } | null)?.spaces;
  if (!Array.isArray(spaces)) return [];
  return spaces.flatMap((space) =>
    (Array.isArray(space?.tabs) ? space.tabs : []).map((tab: any) => ({
      id: String(tab?.id ?? ""),
      name: String(tab?.name ?? "").trim(),
      spaceId: String(space?.id ?? ""),
      terminals: (Array.isArray(tab?.terminals) ? tab.terminals : []).map((t: any) => String(t?.terminal ?? "")),
    })),
  );
}

/** "herdr" -> "herdr fork" -> "herdr fork 2". A fork of a fork counts on from the original name. */
export function forkName(original: string, taken: Iterable<string>): string {
  const used = new Set([...taken].map((n) => n.trim().toLowerCase()));
  const base = original.trim().replace(/ fork(?: \d+)?$/i, "") || "pi";
  for (let n = 1; ; n++) {
    const suffix = n === 1 ? " fork" : ` fork ${n}`;
    const room = MAX_NAME - suffix.length;
    const name = (base.length <= room ? base : `${base.slice(0, room - 1).trimEnd()}…`) + suffix;
    if (!used.has(name.toLowerCase())) return name;
  }
}

/** The last entry that leaves no tool call without a result, or null when nothing can be copied yet. */
export function safeLeaf(branch: readonly Entry[]): string | null {
  const open = new Set<string>();
  let leaf: string | null = null;
  let answered = false;
  for (const entry of branch) {
    const m = entry.type === "message" ? entry.message : undefined;
    if (m?.role === "user" || m?.role === "assistant") open.clear();
    if (m?.role === "assistant") {
      // An aborted or failed answer never gets results: Pi closes its calls itself.
      if (m.stopReason !== "aborted" && m.stopReason !== "error" && Array.isArray(m.content)) {
        for (const part of m.content) if (part?.type === "toolCall") open.add(String(part.id));
      }
    } else if (m?.role === "toolResult") {
      open.delete(String(m.toolCallId));
    }
    if (open.size > 0) continue;
    leaf = entry.id;
    if (m?.role === "assistant" || m?.role === "toolResult") answered = true;
  }
  return answered ? leaf : null;
}

export function forkNote(original: string, name: string): string {
  return [
    `This session is a copy of "${original}", now called "${name}". The original is still running in its own tab.`,
    "The conversation above is background. The original finishes that work: do not continue it, and do not touch its background tasks, subagents, schedules or open questions.",
    "Wait for the next message and work on that.",
  ].join(" ");
}

/** Writes the copy and returns its path. The source file is only read. */
export function copySession(source: string, leafId: string, original: string, name: string): string {
  const copy = SessionManager.open(source);
  for (const entry of copy.getBranch(leafId) as unknown as Entry[]) {
    if (entry.type === "custom" && LINKED_ENTRIES.has(entry.customType ?? "")) entry.data = {};
  }
  const file = copy.createBranchedSession(leafId);
  if (!file || !existsSync(file)) throw new Error("Pi did not write the copy");
  copy.appendSessionInfo(name);
  copy.appendCustomMessageEntry(NOTE_TYPE, forkNote(original, name), true);
  return file;
}

const quote = (s: string) => `'${s.replaceAll("'", `'\\''`)}'`;

/** Pi in a normal shell, so the tab stays open after Pi ends. */
export function launchArgv(file: string, shell = process.env["SHELL"] || "/bin/zsh"): string[] {
  return [shell, "-lic", `pi --session ${quote(file)}; exec ${quote(shell)} -l`];
}

function herdr(args: string[]): Promise<string> {
  const local = join(homedir(), ".local", "bin", "herdr-app");
  const bin = process.env["HERDR_APP_BIN"] || (existsSync(local) ? local : "herdr-app");
  return new Promise((resolve, reject) => {
    execFile(bin, args, { timeout: EXEC_TIMEOUT_MS, maxBuffer: 4 * 1024 * 1024 }, (err, stdout, stderr) => {
      if (err) reject(new Error(String(stderr || err.message).trim().split("\n")[0]));
      else resolve(stdout);
    });
  });
}

async function forkTab(pi: ExtensionAPI, args: string, ctx: ExtensionCommandContext): Promise<void> {
  const terminal = process.env["HC_TERMINAL_ID"]?.trim();
  if (ctx.mode !== "tui" || !terminal) {
    ctx.ui.notify(`/${COMMAND} works in a Herdr tab only.`, "error");
    return;
  }
  const source = ctx.sessionManager.getSessionFile();
  const leaf = safeLeaf(ctx.sessionManager.getBranch() as unknown as Entry[]);
  if (!source || !existsSync(source) || !leaf) {
    ctx.ui.notify("There is nothing to copy yet: wait for the first answer.", "warning");
    return;
  }

  let file: string | undefined;
  try {
    const tabs = listTabs(JSON.parse(await herdr(["ls"])));
    const own = tabs.find((t) => t.terminals.includes(terminal));
    const original = pi.getSessionName()?.trim() || own?.name || basename(ctx.cwd);
    const name = args.trim().replace(/\s+/g, " ").slice(0, MAX_NAME) || forkName(original, tabs.map((t) => t.name));
    if (tabs.some((t) => t.name.toLowerCase() === name.toLowerCase())) {
      ctx.ui.notify(`A tab called "${name}" is open already. Choose another name.`, "warning");
      return;
    }
    file = copySession(source, leaf, original, name);
    await herdr([
      "do", "tab.new",
      "--name", name,
      "--folder", ctx.cwd,
      "--argv", JSON.stringify(launchArgv(file)),
      ...(own ? ["--space", own.spaceId] : []),
    ]);
    ctx.ui.notify(`Copied to the new tab "${name}".`, "info");
  } catch (error) {
    const why = error instanceof Error ? error.message : String(error);
    const rest = file ? ` The copy is saved. Open it with: pi --session ${quote(file)}` : "";
    ctx.ui.notify(`The new tab was not opened: ${why}.${rest}`, "error");
  }
}

export default function (pi: ExtensionAPI) {
  pi.registerCommand(COMMAND, {
    description: "Copy this session into a new Herdr tab: /fork-tab [name]",
    handler: (args, ctx) => forkTab(pi, args, ctx),
  });
}
