# agentic extensions

Extensions for [Pi](https://github.com/earendil-works/pi).

## `herdr-fork-tab`

Copies the current session into a new [Herdr](https://herdr.dev) tab. The original keeps running and does not change.

```
/fork-tab                 # "api" becomes "api fork", then "api fork 2"
/fork-tab side question   # choose the name yourself
```

- **Works while the agent is busy.** The copy then ends before the tool calls that have no result yet.
- **The copy knows that it is a copy.** A note tells it to leave the original's work alone and to wait for you.
- **The copy stands on its own.** It drops the links to the original's Antigravity conversation and to its undelivered subagent results.
- **Same folder and model.** Command-line flags of the original (for example `--no-skills`) are not repeated.

Pi's own `/fork` and `/clone` replace the session in the current tab instead. They cannot be overridden, so this command has its own name.

### Install

Needs the Herdr app with its `herdr-app` command. Tested on macOS with Pi 1.11.0 and Herdr 0.1.21.

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/extensions/herdr-fork-tab/herdr-fork-tab.ts \
  -o ~/.pi/agent/extensions/herdr-fork-tab.ts
```

Then restart Pi, or run `/reload`.

### Develop

```sh
cd extensions/herdr-fork-tab && npm install && npm test
```

The tests need Node 22.18 or later.
