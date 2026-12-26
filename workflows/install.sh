#!/bin/sh
# Install the design-ui workflow for Pi.
#   workflows/install.sh [--force]
# An installed file that differs is kept unless you pass --force.
set -eu

here="$(cd "$(dirname "$0")" && pwd)/design-ui"
agent="${HOME}/.pi/agent"
force=0
case "${1:-}" in
    "") ;;
    --force) force=1 ;;
    *) echo "usage: $0 [--force]" >&2; exit 2 ;;
esac
kept=0

put() { # put <source file> <target file>
    if [ -f "$2" ] && cmp -s "$1" "$2"; then return; fi
    if [ -e "$2" ] && [ "${force}" -eq 0 ]; then
        echo "kept      $2 (differs; use --force to replace it)"; kept=1; return
    fi
    mkdir -p "$(dirname "$2")"
    cp "$1" "$2"
    echo "installed $2"
}

for file in index.ts design-ui.ts gate.mjs; do
    put "${here}/${file}" "${agent}/extensions/design-ui-workflow/${file}"
done
put "${here}/prompt.md" "${agent}/prompts/design-ui.md"

for need in "${HOME}/.agents/skills/ui-designer/SKILL.md" "${agent}/agents/ui-critic.md"; do
    [ -f "${need}" ] || echo "missing   ${need} (run roles/install.sh pi)" >&2
done
exit "${kept}"
