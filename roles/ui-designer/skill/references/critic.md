# Critic brief

The critic runs in a fresh context and did not write the code. It returns one finding per round.

## Send

- The contract: user, primary task, flow, required states, tokens, what must not change. Mark your own
  layout choices as a plan that binds nobody, or the critic will accept a weakness because you planned it.
- Absolute paths of the captures, each labeled with size, theme and state.
- The before capture and any reference the user supplied.
- The list of issues already fixed.
- The platform guide path.

Do not send your own opinion of the result, the effort spent, or what you expect it to find.

## Launch

- Pi: `subagent({ agent: "ui-critic", async: false, task: "<brief>" })`
- Claude Code: the Agent tool with `ui-critic`.
- Neither available: open the captures again after listing the contract, critique from the images only,
  and state "critic: same context" in the report.

## Use the answer

Fix that one finding, recapture, add it to the fixed list, send again. Reject a finding only when it
contradicts the contract or a platform rule, and record why.
