# agentic roles

Agent roles for [Pi](https://github.com/earendil-works/pi) and Claude Code. Each role has one text, plus one small settings file per harness.

| Role | What it does |
|---|---|
| [`ui-designer`](ui-designer/ROLE.md) | Designs and builds any interface: web, mobile or desktop. Works in a loop of screenshot, self-critique and fix. Comes with a [skill](ui-designer/skill/SKILL.md) that holds the process and the platform guides. |
| [`ui-critic`](ui-critic/ROLE.md) | Read-only. Judges the screenshots from a fresh context and returns the single worst problem, or "nothing material". |
| [`code-critic`](code-critic/ROLE.md) | Read-only adversarial systems & correctness critic. Traces real source paths from a fresh context for data loss, false success, OOM bypasses, replication/multi-core divergence, and smoke-test gaps before handover. |

Use `ui-designer` with `ui-critic` for UI work, and run `code-critic` proactively before handing over any non-trivial backend, storage, security, or distributed-systems change.

## Install

```sh
git clone https://github.com/jonaienq/agentic && cd agentic
roles/install.sh pi                         # every role
roles/install.sh claude-code ui-critic      # one role
```

- Files you changed are kept unless you add `--force`.
- Pi needs the [`pi-subagents`](https://www.npmjs.com/package/pi-subagents) package. Its roles use your session's model; add a `model:` line to the installed file to choose another one.
- The designer works better with a few third-party design skills. They are optional: see the [list and install command](ui-designer/skill/references/skills.md).

## Layout

```
roles/<role>/
  ROLE.md            the instructions, shared by every harness
  pi.yaml            Pi settings
  claude-code.yaml   Claude Code settings
  skill/             optional skill that installs with the role
```

To add a role, create its folder with these files and add a row to the table.
