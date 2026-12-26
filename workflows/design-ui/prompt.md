---
description: Design or improve a UI with enforced reviews, screenshots and a critic loop
argument-hint: "<what to design, and where>"
---
Start the registered workflow function `designUi` for this request:

$ARGUMENTS

Call the `workflow` tool once with `name: "design-ui"`, `script: "return await designUi(args)"` and these `args`:
- `task`: the request in full, with absolute paths and every constraint from this conversation. Do not add design opinions.
- `projectRules`: absolute paths of design rule files in this repository, if there are any.
- `references`: images or URLs that the user gave, if any.
- `checks`: the repository's own typecheck, lint or test commands for the files in question, if there are any. Never a formatter that covers the whole tree.
- `approveDirection`: true only when the user wants to see the direction before the build.
- `answers`: leave it out on the first start.
- `platform`: leave it out unless the user named one.

Run it in the background. Do not design, edit or review the same files yourself while it runs.

If the status is `needs-answers`, ask the user the `blockingQuestions` (with `ask_user_question` when you have it), with each assumption as the recommended option. Then start it again with the same `args` plus their `answers`, each as "question: answer".

When it ends, open the final captures, then report: the status, what changed, the open questions about the product, the weakest detail left, the findings that are still open or were declined with their reasons, and what was not verified. Say `unfinished` when the status is `unfinished`. Do not call it done.
