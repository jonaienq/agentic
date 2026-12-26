#!/bin/sh
# Install agent roles and their skills for Pi or Claude Code.
#   roles/install.sh [--force] pi|claude-code [role...]     (default: every role)
# An installed file that differs is kept unless you pass --force.
set -eu

here="$(cd "$(dirname "$0")" && pwd)"
force=0
if [ "${1:-}" = "--force" ]; then force=1; shift; fi

case "${1:-}" in
    pi)          agents="${HOME}/.pi/agent/agents"; skills="${HOME}/.agents/skills" ;;
    claude-code) agents="${HOME}/.claude/agents";   skills="${HOME}/.claude/skills" ;;
    *) echo "usage: $0 [--force] pi|claude-code [role...]" >&2; exit 2 ;;
esac
harness="$1"; shift

if [ $# -eq 0 ]; then
    for dir in "${here}"/*/; do set -- "$@" "$(basename "${dir}")"; done
fi
for role in "$@"; do
    case "${role}" in ""|.*|*/*) echo "error: bad role name '${role}'" >&2; exit 2 ;; esac
    [ -f "${here}/${role}/${harness}.yaml" ] || { echo "error: no role '${role}' for ${harness}" >&2; exit 2; }
done

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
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

for role in "$@"; do
    { echo "---"; cat "${here}/${role}/${harness}.yaml"; echo "---"; echo; cat "${here}/${role}/ROLE.md"; } > "${tmp}/role.md"
    put "${tmp}/role.md" "${agents}/${role}.md"
    skill="${here}/${role}/skill"
    if [ -d "${skill}" ]; then
        find "${skill}" -type f > "${tmp}/files"
        while IFS= read -r file; do
            put "${file}" "${skills}/${role}/${file#"${skill}"/}"
        done < "${tmp}/files"
    fi
done
exit "${kept}"
