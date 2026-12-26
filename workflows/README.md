# agentic workflows

Workflows for [Pi](https://github.com/earendil-works/pi). A workflow is a script that runs a job in a fixed order, so an agent cannot skip a step.

## `design-ui`

Designs or improves a screen, a redesign or a whole flow, with the [`ui-designer` and `ui-critic` roles](../roles/README.md).

```
/design-ui the settings page in /path/to/app
```

| Step | What happens |
|---|---|
| 1. Contract | The designer writes down the user, the main task, the flow, the design system, the states and the captures to take. When a missing fact would change the design, the run stops here and asks you. |
| 2. Build | The designer builds, reads its own screenshots and fixes what is weak. |
| 3. Capture check | A script rejects captures that are missing, identical or older than the last edit. This runs after every build and fix. |
| 4. Reviews | Read-only reviewers check flow, design system, generic look, states, accessibility and motion, each in a fresh context. |
| 5. Fix and recheck | The designer fixes each finding or declines it with a reason. Reviewers with blocking findings look again. |
| 6. Critic | A fresh critic names the biggest problem. Fix, capture, repeat, up to 5 rounds. |
| 7. Final check | One reviewer checks that the fixes broke nothing. Then your own check commands run. |

The result is `passed`, `unfinished`, `stopped` or `needs-answers`, with the captures, open findings, open questions and what was not verified.

### Before you use it

- **It is new.** It has done full runs on one small web page only. Native apps, larger projects and the motion reviewer are not tested yet. Look at the captures yourself: `passed` is the opinion of the reviewers.
- **It is slow.** The test runs took 26 to 30 minutes each. For a small change, use the `ui-designer` role.
- The designer can edit files and run shell commands. Start from a clean Git state.

### Install

```sh
pi install npm:pi-extensible-workflows
git clone https://github.com/jonaienq/agentic && cd agentic
roles/install.sh pi
workflows/install.sh
```

Then restart Pi, or run `/reload`. Tested on macOS with Pi 1.11.0 and `pi-extensible-workflows` 6.4.0.

- **Models:** the `model:` and `thinking:` lines in `~/.pi/agent/agents/ui-designer.md` and `ui-critic.md` choose the models. Without them, your session's model does everything. The critic needs a model that can read images.
- **Skills:** the reviewers use a few [third-party skills](../roles/ui-designer/skill/references/skills.md) when they are installed, and work without them.
- **New platform:** add a guide to `~/.agents/skills/ui-designer/references/`. Its file name becomes a platform.

### Develop

```sh
cd workflows/design-ui && node --test design-ui.test.ts
```

The tests use a fake model with the real capture check. They need Node 22.18 or later.
