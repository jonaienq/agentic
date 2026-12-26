# Design skills: source, use, install

These skills belong to their authors and are not copied here. Install the ones you need, and load only what
the job needs.

## Core sources

| Source | Installed skills | Best at | Avoid for |
|---|---|---|---|
| [Impeccable](https://github.com/pbakaus/impeccable) | `impeccable` | Improving existing screens; one playbook per move; web slop detector | Its `live` mode in an agent run |
| [Vercel Web Interface Guidelines](https://github.com/vercel-labs/web-interface-guidelines) | `web-design-guidelines` (from [agent-skills](https://github.com/vercel-labs/agent-skills)) | Accessibility, forms, focus, performance audit | Visual direction |
| [Anti UI Slop, Uizze](https://uizze.com) ([repo](https://github.com/uizze/uizze)) | `anti-ui-slop` | Finish gate, state coverage, separate critic | Its paid reference search, unless connected |
| [Details that make interfaces feel better](https://jakub.kr/writing/details-that-make-interfaces-feel-better) ([repo](https://github.com/jakubkrehel/make-interfaces-feel-better)) | `make-interfaces-feel-better` | Radii, optical alignment, icons, stable labels | Layout or direction |
| [Taste Skill](https://github.com/Leonxlnx/taste-skill) | `design-taste-frontend`, `taste-copywriting` | New marketing pages and portfolios; UI copy | Refining product UI |
| [Emil Kowalski](https://github.com/emilkowalski/skills) | see below | Component feel and motion | Layout and color |
| [affectUI](https://affectui.com) ([repo](https://github.com/flohoeller/affectui)) | `affectui` | Agent, chat, approval and cost interfaces | Non-AI products; Pro items without a key |

## Emil Kowalski's skills

| Skill | Use |
|---|---|
| `emil-design-eng` | Component feel; default when no narrower one fits |
| `animate`, `animate-expo` | Build one animation on web, or in React Native |
| `gestures` | Drag, swipe, sheets |
| `interrupt-ui` | Animations that jump or ignore quick clicks |
| `review-animations`, `improve-animations` | Review a diff, or plan fixes for a whole codebase |
| `find-animation-opportunities` | Where motion would help |
| `animation-performance`, `fix-layout-shift` | Dropped frames; content that jumps |
| `mobile-native` | Web app that feels wrong on a phone |
| `apple-design`, `animation-vocabulary` | Physical motion principles; naming an effect |
| `break-ui`, `ui-research`, `pick-ui-library` | Worst-case data; how others solve it; library choice |

## Platform and lookup

| Skill | Source |
|---|---|
| `ios-design-guidelines`, `android-design-guidelines`, `macos-design-guidelines` | [platform-design-skills](https://github.com/ehmo/platform-design-skills) |
| `swiftui-expert-skill` | [avdlee/swiftui-agent-skill](https://github.com/avdlee/swiftui-agent-skill) |
| `swiftui-animation` | [dpearson2699/swift-ios-skills](https://github.com/dpearson2699/swift-ios-skills) |
| `swiftui-liquid-glass`, `swiftui-performance-audit` | [dimillian/skills](https://github.com/dimillian/skills) |
| `ui-ux-pro-max` | [repo](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill). Query one narrow domain with its `scripts/search.py "<query>" --domain style`. Results are input, not a verdict. |

## Install and update

```bash
export DISABLE_TELEMETRY=1
npx -y skills add <owner/repo> -s <skill> -g -a codex claude-code --symlink -y
npx -y skills check -g                    # what is behind
```

Name both agents: `-a claude-code` alone makes a second copy that goes out of date. Read the upstream code
before you install or update, because skills run with full agent permissions. Update between design tasks,
never during one.

## Further reading

The separate critic and the phased review also draw on
[claude-code-workflows](https://github.com/OneRedOak/claude-code-workflows),
[awesome-claude-code-subagents](https://github.com/VoltAgent/awesome-claude-code-subagents),
[UI taste loop](https://gethabit.dev/loops/ui-taste-loop) and
[UI design skills compared](https://www.molveau.ca/guides/ui-design-skills-compared).
