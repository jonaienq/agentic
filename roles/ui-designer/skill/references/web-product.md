# Web apps, dashboards, tools and docs

The interface disappears into the task. Familiar beats surprising.

## Skills

- Start: `impeccable` with `reference/operate.md`, and `reference/craft-floor.md` before editing.
- Agent runs, chat, approvals, cost and usage: `affectui`. It ships React components. On another stack,
  use its item notes (`references/items/<slug>.md`) as pattern references only.
- Before finishing: `web-design-guidelines` on the changed files.
- Components with a known library answer (toast, dialog, command menu): `pick-ui-library`.
- Content that jumps on load or update: `fix-layout-shift`.

## Rules

- Put the answer first: what needs me, what changed, what to do next.
- One accent for action, selection and state. Status is never color alone.
- One font family, fixed sizes, 1.125 to 1.2 between steps. Tabular numbers for changing values.
- Every control has default, hover, focus, active, disabled, loading and error.
- Every data view has loading, empty, error and full. Empty states say what to do next.
- Pick columns from the item count: no orphan card, equal heights in a row, actions aligned.
- Group or collapse long lists. Twelve equal cards mean nothing is important.
- Motion shows a state change. No page-load choreography.

## Verify

Use a throwaway headless browser, never the user's own. With [Playwright](https://playwright.dev) (run
`npx playwright install chromium` once):

```bash
URL=http://127.0.0.1:3000/
for size in 1440,900 768,1024 390,844; do
  npx playwright screenshot --full-page --viewport-size="$size" --wait-for-timeout=3000 "$URL" "/tmp/ui-$size.png"
done
npx playwright screenshot --full-page --color-scheme=dark --wait-for-timeout=3000 "$URL" /tmp/ui-dark.png
```

A capture wider than its viewport means the page scrolls sideways.

Also check dark and light, keyboard order and focus, reduced motion, and the console for errors. With
`impeccable` installed, run its `scripts/impeccable detect <files>` with `DO_NOT_TRACK=1`; treat hits as leads.
Capture single components when a full page hides the detail.
