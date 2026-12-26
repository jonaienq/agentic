# agentic

Everything for working with coding agents, in one repository.

| Part | What it is |
|---|---|
| [`tools/`](tools/README.md) | 15 fast command-line tools in C23, for search, JSON, YAML, text and disk work. |
| [`roles/`](roles/README.md) | Agent roles for Pi and Claude Code. The first two are a UI designer and a UI critic. |
| [`AGENTS.md`](AGENTS.md) | Generic working rules for coding agents. Copy it into any project. |

## Install the tools

```sh
brew install jonaienq/tap/agentic
```

Or without Homebrew, on macOS arm64 and Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
```

## Install the roles

```sh
git clone https://github.com/jonaienq/agentic && cd agentic
roles/install.sh pi             # or: roles/install.sh claude-code
```

## Use the rules

This replaces any `AGENTS.md` in the current folder:

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/AGENTS.md -o AGENTS.md
```

## Contributing

Commits follow [Conventional Commits](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
