# Flows and information architecture

Read this when the work adds or changes a page, a navigation item, a multi-step task, or an action with
consequences. Settle the flow before the layout. A polished screen in the wrong flow still fails.

## Map it first

Write these down in the contract, in plain words:

1. **Entry.** Where the user comes from and what they already know: a menu, an alert, a shared link, an
   email. A shared link must open the same view, with its filters.
2. **Goal.** What they can say when they are done.
3. **Path.** Each step, with what the user must know to take it. Remove each step that only exists
   because of the system.
4. **Exits.** Cancel, back, finish, fail. For each one: where the user lands and what happened to their work.

## Structure and navigation

- Group by what users do or look for, not by team, table or API.
- One home for each thing. Other places link to it.
- Use the user's word for a thing, and the same word in the menu, the title, the button and the result.
- The current place is visible: active item, title, and a way up for nested pages.
- Overview, then list, then detail. Going back keeps filters, sort and scroll position.
- View state that people share or reload (tab, filter, time range, selected item) lives in the URL.
- Add a navigation item only for something that people return to. Otherwise put it where the need appears.
- Check who sees it. A user with less access gets a clear reason, not a dead end or an empty page.

## Actions with consequences

Before the user commits, the screen answers all of these:

- **What** exactly is affected, by name.
- **Which** version, source, target or amount is used.
- **What happens** to the current state, and can it be undone.
- **How long**, when it is not instant.

After it: show that it started, its progress, its result, and the next step. On failure, say what failed,
what did not change, and how to go on. Prefer undo to a confirmation for small reversible actions.

## Missing facts

If the product does not say which source, what is overwritten or what happens next, that is an **open
question**. Do not invent the answer, and do not write copy that hides the gap.

- When the answer changes what you build for the main task, ask before you build.
- Otherwise build on a stated assumption and report it.
- Report the gap to the person who asked, not to the user of the screen. An action that was asked for stays
  on the screen and looks finished, also when its backend is only a placeholder today. Never remove it,
  weaken its label or write "this does not work" to be honest.

## Check

- Walk the main task from its real entry with only what the screen says. At each step: do I know where I
  am, what to do next, and what will happen?
- Walk it again when it fails, when there is nothing, and when the user changes their mind halfway.
- Count the steps and decisions before and after the change. More needs a reason.
- Open a deep link directly, reload in the middle, and press back.
