// Run: node --test design-ui.test.ts
// The model is faked. The gate script, the files and the captures are real.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { deflateSync } from "node:zlib";

// A home folder with only the two roles, as after a fresh install without any third-party skill.
const home = mkdtempSync("/tmp/design-ui-home-");
process.env.HOME = home;
const role = join(home, ".pi/agent/agents/ui-critic.md");
for (const file of [role, ...["SKILL", "references/web-product", "references/desktop", "references/flows", "references/critic"].map((name) => join(home, `.agents/skills/ui-designer/${name}.md`))]) {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, "stub");
}
const { cleanShots, designUi, LENSES, PLATFORMS } = await import("./design-ui.ts");
test.after(() => rmSync(home, { recursive: true, force: true }));

let shade = 0;
/** A PNG header with unique bytes is enough for the gate. */
function png(width = 800, height = 600) {
  const head = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(head);
  head.writeUInt32BE(width, 16);
  head.writeUInt32BE(height, 20);
  return Buffer.concat([head, deflateSync(Buffer.from(`shade ${(shade += 1)}`))]);
}

type Options = {
  capture?: (paths: string[], turn: number, file: string) => void;
  review?: (lens: string, call: number, ids: string[]) => any;
  critic?: (call: number, ids: string[]) => any;
  final?: (call: number, ids: string[]) => any;
  respond?: (ids: string[]) => any[];
  approve?: boolean;
  blocking?: object[];
  input?: object;
};

const seen = (ids: string[]) => ids.map((id) => ({ id, saw: "the screen" }));
const clean = (ids: string[]) => ({ opened: seen(ids), findings: [], addShots: [], checked: "all" });
const nothing = (ids: string[]) => ({ opened: seen(ids), verdict: "nothing-material", where: "", evidence: "", cost: "", fix: "", checked: "spacing", weakestRemaining: "gap" });
const problem = (ids: string[], where = "header") => ({ ...nothing(ids), verdict: "finding", where, evidence: "It overlaps.", cost: "Unreadable.", fix: "Add a gap." });
const must = (where: string) => ({ severity: "must", where, evidence: `${where} is broken`, fix: "fix it" });

async function run(options: Options = {}) {
  const project = mkdtempSync("/tmp/design-ui-test-");
  const file = join(project, "page.html");
  writeFileSync(file, "<h1>Hi</h1>");
  const calls: string[] = [];
  const prompts: Record<string, string[]> = {};
  const count: Record<string, number> = {};
  const checkpoints: any[] = [];
  let turn = 0;

  const agent: any = async (prompt: string, { label, skills }: any) => {
    assert.deepEqual(skills, ["!*"]);
    const name = label.replace(" (again)", "");
    calls.push(label);
    (prompts[name] ??= []).push(prompt);
    const ids = [...prompt.split("<captures>")[1].split("</captures>")[0].matchAll(/^- ([\w-]+):/gm)].map((m) => m[1]);
    const kind = name.startsWith("Critic") ? "critic" : name;
    count[kind] = (count[kind] ?? 0) + 1;
    if (kind === "critic") return options.critic?.(count[kind], ids) ?? nothing(ids);
    if (kind === "Final check") return options.final?.(count[kind], ids) ?? clean(ids);
    return options.review?.(name.replace("Review: ", ""), count[kind], ids) ?? clean(ids);
  };
  agent.create = ({ skills }: any) => (assert.deepEqual(skills, ["!*"]), {
    send: async (prompt: string) => {
      calls.push("Designer");
      (prompts.Designer ??= []).push(prompt);
      if (prompt.startsWith("Write the design contract")) {
        return {
          platform: "web-product", user: "ops", primaryTask: "see status", idea: "timeline", existing: false, scope: [project],
          designSystem: { source: "none", rules: [] }, projectRules: [], mustNotChange: [], flow: ["open"], states: ["empty"], plan: ["stack the button"], openQuestions: ["Which backup is restored?"], blocking: options.blocking ?? [], hasMotion: false,
          shots: [{ id: "Desktop Dark", what: "desktop" }, { id: "phone", what: "phone" }], before: [],
        };
      }
      turn += 1;
      const paths = [...prompt.matchAll(/^- (\/\S+\.png):/gm)].map((m) => m[1]);
      if (paths.length) lastPaths = paths;
      writeFileSync(file, `<h1>${turn}</h1>`);
      if (options.capture) options.capture(lastPaths, turn, file);
      else for (const path of lastPaths) writeFileSync(path, png());
      const ids = [...prompt.matchAll(/"id": "([^"]+)"/g)].map((m) => m[1]);
      return {
        summary: `turn ${turn}`, changedFiles: [file], selfCritique: [{ weakest: "gap", fix: "added" }],
        responses: options.respond?.(ids) ?? ids.map((id) => ({ id, action: "fixed", reason: "done" })), checks: [], notVerified: [], openQuestions: turn === 1 ? ["Is there an undo?"] : [],
      };
    },
  });
  let lastPaths: string[] = [];

  const ctx = {
    agent,
    parallel: async (_name: string, tasks: Record<string, () => Promise<unknown>>) =>
      Object.fromEntries(await Promise.all(Object.entries(tasks).map(async ([key, task]) => [key, await task()]))),
    phase: () => {},
    log: () => {},
    checkpoint: async (value: any) => (checkpoints.push(value), options.approve ?? true),
    shell: async (command: string, { env }: any = {}) => {
      const res = spawnSync(command, { shell: true, encoding: "utf8", env: { ...process.env, ...env } });
      return { exitCode: res.status, stdout: res.stdout, stderr: res.stderr };
    },
  };
  const result: any = await designUi({ task: "Build a status page", ...options.input }, ctx);
  rmSync(project, { recursive: true, force: true });
  rmSync(result.captureDirectory, { recursive: true, force: true });
  return { result, calls, prompts, checkpoints };
}

test("clean run: every reviewer runs once, motion is skipped, the critic ends it", async () => {
  const { result, calls } = await run();
  assert.equal(result.status, "passed");
  assert.deepEqual(calls.slice(0, 2), ["Designer", "Designer"]);
  assert.deepEqual(calls.slice(2, 7).sort(), ["Review: accessibility", "Review: anti-slop", "Review: design-system", "Review: flow", "Review: states"]);
  assert.deepEqual(calls.slice(7), ["Critic 1"]);
  assert.deepEqual(result.openQuestions, ["Which backup is restored?", "Is there an undo?"]);
  assert.equal(result.weakestDetailLeft, "gap");
  assert.deepEqual(result.captures.map((c: any) => c.id), ["desktop-dark", "phone"]);
});

test("missing captures never reach a reviewer", async () => {
  const { result, calls } = await run({ capture: () => {} });
  assert.equal(result.status, "unfinished");
  assert.match(result.reason, /valid captures in 3 attempts/);
  assert.ok(calls.every((name) => name === "Designer"));
});

test("identical captures and captures older than the code are rejected", async () => {
  const { result } = await run({
    capture: (paths, turn, file) => {
      if (turn === 1) {
        const same = png();
        for (const path of paths) writeFileSync(path, same);
      } else {
        for (const path of paths) writeFileSync(path, png());
        if (turn === 2) {
          Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 20);
          writeFileSync(file, "late edit");
        }
      }
    },
  });
  assert.equal(result.status, "passed");
  const rejected = result.history.filter((h: any) => h.step.startsWith("Capture check")).map((h: any) => h.result);
  assert.match(rejected[0], /identical to/);
  assert.match(rejected[1], /edited after the captures/);
});

test("a panel finding is fixed, rechecked by the same lens only, then finally checked", async () => {
  const { result, calls } = await run({
    review: (lens, call, ids) => (lens === "states" && call === 1 ? { ...clean(ids), findings: [must("list")], addShots: [{ id: "empty", what: "empty list" }] } : undefined),
  });
  assert.equal(result.status, "passed");
  assert.equal(calls.filter((c) => c === "Review: states").length, 2);
  assert.equal(calls.filter((c) => c === "Review: anti-slop").length, 1);
  assert.deepEqual(calls.slice(-2), ["Critic 1", "Final check"]);
  assert.ok(result.captures.some((c: any) => c.id === "empty"));
});

test("a new state without other findings still gets a final check", async () => {
  const { calls } = await run({ review: (lens, _call, ids) => (lens === "states" ? { ...clean(ids), addShots: [{ id: "empty", what: "empty" }] } : undefined) });
  assert.deepEqual(calls.slice(-2), ["Critic 1", "Final check"]);
});

test("a blocking panel finding that is never fixed cannot pass", async () => {
  const { result, prompts } = await run({
    review: (lens, _call, ids) => (lens === "accessibility" ? { ...clean(ids), findings: [must("contrast")] } : undefined),
    critic: (_call, ids) => problem(ids),
    input: { maxRounds: 2 },
  });
  assert.equal(result.status, "unfinished");
  assert.deepEqual(result.openFindings.map((f: any) => f.where), ["contrast", "header"]);
  assert.equal(prompts["Final check"], undefined);
});

test("the final check can send the work back", async () => {
  const { result, calls } = await run({
    critic: (call, ids) => (call === 1 ? problem(ids) : undefined),
    final: (call, ids) => (call === 1 ? { ...clean(ids), findings: [must("footer")] } : undefined),
  });
  assert.equal(result.status, "passed");
  assert.deepEqual(calls.slice(7), ["Critic 1", "Designer", "Critic 2", "Final check", "Designer", "Critic 3", "Final check"]);
});

test("a critic that skips a capture is asked again and never counts as a pass", async () => {
  const { result, calls } = await run({ critic: (_call, ids) => nothing(ids.slice(1)), input: { maxRounds: 1 } });
  assert.equal(result.status, "unfinished");
  assert.deepEqual(calls.slice(-2), ["Critic 1", "Critic 1 (again)"]);
});

test("a declined finding reaches the next critic with its reason", async () => {
  const { result, prompts } = await run({
    critic: (call, ids) => (call === 1 ? problem(ids) : undefined),
    respond: (ids) => ids.map((id) => ({ id, action: "declined", reason: "The contract asks for it" })),
  });
  assert.equal(result.declined.length, 1);
  assert.match(prompts["Critic 2"][0], /The contract asks for it/);
});

test("a failing project check blocks the pass", async () => {
  const { result } = await run({ input: { checks: ["echo broken; exit 3"], maxRounds: 1 } });
  assert.equal(result.status, "unfinished");
  assert.match(result.openFindings[0].evidence, /Exit code 3\. broken/);
});

test("a blocking question stops before the build, and an answer lets it go on", async () => {
  const blocking = [{ question: "Which backup?", assumption: "The last good one" }];
  const first = await run({ blocking });
  assert.equal(first.result.status, "needs-answers");
  assert.deepEqual(first.result.blockingQuestions, blocking);
  assert.deepEqual(first.calls, ["Designer"]);
  const second = await run({ blocking, input: { answers: ["The last good one"] } });
  assert.equal(second.result.status, "passed");
  assert.match(second.prompts.Designer[0], /as binding as the task\):\nThe last good one/);
  assert.match(second.prompts["Critic 1"][0], /<answers-from-the-user>\nThe last good one/);
  const assumed = await run({ blocking, input: { answers: [] } });
  assert.equal(assumed.result.status, "passed");
  assert.ok(assumed.result.openQuestions.some((q: string) => q.includes("Built on this assumption: The last good one")));
});

test("a rejected direction stops before the build, with a checkpoint under 4 KB", async () => {
  const { result, calls, checkpoints } = await run({ approve: false, input: { approveDirection: true } });
  assert.equal(result.status, "stopped");
  assert.deepEqual(calls, ["Designer"]);
  assert.ok(Buffer.byteLength(JSON.stringify(checkpoints[0].context)) < 4096);
  assert.equal(existsSync(checkpoints[0].context.fullContract), false); // removed with the capture folder
});

test("platforms come from the installed guides, and missing optional skills are left out", () => {
  assert.deepEqual(PLATFORMS, ["desktop", "web-product"]);
  assert.deepEqual(LENSES.flatMap((lens) => lens.read), ["ui-designer/references/flows.md"]);
});

test("a missing role stops with a clear message", async () => {
  renameSync(role, `${role}.off`);
  await assert.rejects(run(), /Install the ui-designer and ui-critic roles first/);
  renameSync(`${role}.off`, role);
});

test("shot ids become safe, unique file names", () => {
  assert.deepEqual(cleanShots([{ id: "../A b", what: "" }, { id: "a-b", what: "" }, { id: "//", what: "" }]).map((s) => s.id), ["a-b"]);
});
