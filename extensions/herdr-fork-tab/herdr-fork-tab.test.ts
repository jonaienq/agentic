// Run: npm install && npm test
// The sessions and their files are real. Herdr is not needed.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { copySession, forkName, launchArgv, listTabs, safeLeaf } from "./herdr-fork-tab.ts";

const user = (id: string) => ({ type: "message", id, message: { role: "user", content: "x" } });
const assistant = (id: string, calls: string[] = [], stopReason = "stop") => ({
  type: "message",
  id,
  message: { role: "assistant", stopReason, content: calls.map((call) => ({ type: "toolCall", id: call })) },
});
const result = (id: string, toolCallId: string) => ({ type: "message", id, message: { role: "toolResult", toolCallId } });

test("a copy gets the next free name", () => {
  assert.equal(forkName("api", ["api"]), "api fork");
  assert.equal(forkName("api", ["api", "API Fork"]), "api fork 2");
  assert.equal(forkName("api fork", ["api", "api fork"]), "api fork 2");
  const long = "a very long session name that never seems to end";
  const first = forkName(long, []);
  assert.ok(first.length <= 40 && first.endsWith("… fork"), first);
  assert.ok(forkName(long, [first]).endsWith(" fork 2"));
});

test("a copy never ends in a tool call without a result", () => {
  const cases: [string, unknown[], string | null][] = [
    ["empty", [], null],
    ["no answer yet", [user("1")], null],
    ["finished answer", [user("1"), assistant("2")], "2"],
    ["first call still running", [user("1"), assistant("2", ["a", "b"]), result("3", "a")], null],
    ["later call still running", [user("1"), assistant("2", ["a"]), result("3", "a"), assistant("4", ["b", "c"]), result("5", "c")], "3"],
    ["aborted answer", [user("1"), assistant("2", ["a"], "aborted"), user("3")], "3"],
  ];
  for (const [name, branch, leaf] of cases) assert.equal(safeLeaf(branch as never), leaf, name);
});

test("the copy stands on its own and the original does not change", () => {
  const dir = mkdtempSync(join(tmpdir(), "fork-tab-"));
  try {
    const session = SessionManager.create(dir, dir);
    session.appendMessage({ role: "user", content: "hello", timestamp: 1 } as never);
    session.appendCustomEntry("antigravity-acp-session", { sessionId: "linked-conversation", cwd: dir });
    session.appendMessage({ role: "assistant", content: [{ type: "text", text: "hi" }], stopReason: "stop", timestamp: 2 } as never);
    session.appendCustomEntry("subagent-notify-pending", { message: { content: "undelivered-result" } });
    session.appendSessionInfo("api");
    const source = session.getSessionFile()!;
    const before = readFileSync(source, "utf8");

    const file = copySession(source, session.getLeafId()!, "api", "api fork");

    assert.equal(readFileSync(source, "utf8"), before);
    assert.doesNotMatch(readFileSync(file, "utf8"), /linked-conversation|undelivered-result/);
    const copy = SessionManager.open(file);
    assert.notEqual(copy.getSessionId(), session.getSessionId());
    assert.equal(copy.getHeader()?.parentSession, source);
    assert.equal(copy.getSessionName(), "api fork");
    const context = JSON.stringify(copy.buildContextEntries());
    assert.match(context, /hello/);
    assert.match(context, /This session is a copy of/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Pi starts in a shell and the path is quoted", () => {
  assert.deepEqual(launchArgv("/a/it's.jsonl", "/bin/zsh"), ["/bin/zsh", "-lic", "pi --session '/a/it'\\''s.jsonl'; exec '/bin/zsh' -l"]);
});

test("tabs are read from herdr-app ls", () => {
  assert.deepEqual(listTabs(null), []);
  assert.deepEqual(listTabs({ spaces: [{ id: "s1", tabs: [{ id: "t", name: "api ", terminals: [{ terminal: "t7" }] }] }] }), [
    { id: "t", name: "api", spaceId: "s1", terminals: ["t7"] },
  ]);
});
