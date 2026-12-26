#!/bin/sh
# Install the unified agentic C23 CLI suite (15 zero-dependency binaries):
#   cfd crg cjq cawk cdu cyq cflock csd cjsonl ctypos cwt csed csort cuniq cwc
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
#   TOOLS="cfd crg cjq cawk" INSTALL_DIR=/usr/local/bin curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
set -eu

REPO="jonaienq/agentic"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
TOOLS="${TOOLS:-cfd crg cjq cawk cdu cyq cflock csd cjsonl ctypos cwt csed csort cuniq cwc}"

os="$(uname -s)"
arch="$(uname -m)"

case "${os}:${arch}" in
    Darwin:arm64|Darwin:aarch64)
        target="aarch64-apple-darwin"
        ;;
    Linux:x86_64|Linux:amd64)
        target="x86_64-unknown-linux-musl"
        ;;
    Linux:aarch64|Linux:arm64)
        target="aarch64-unknown-linux-musl"
        ;;
    *)
        echo "error: unsupported platform ${os}/${arch}" >&2
        echo "Build from source: https://github.com/${REPO}/tree/main/tools#building" >&2
        exit 1
        ;;
esac

if [ -n "${VERSION:-}" ]; then
    tag="${VERSION}"
else
    latest_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
    tag="${latest_url##*/}"
    if [ -z "${tag}" ] || [ "${tag}" = "releases" ] || [ "${tag}" = "latest" ]; then
        echo "error: could not resolve latest release tag for ${REPO}" >&2
        exit 1
    fi
fi

pkg="agentic-${tag}-${target}"
tarball="${pkg}.tar.gz"
base_url="https://github.com/${REPO}/releases/download/${tag}"

tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir}"' EXIT

echo "Downloading agentic ${tag} (${target})..."
curl -fsSL "${base_url}/${tarball}" -o "${tmpdir}/${tarball}"
curl -fsSL "${base_url}/SHA256SUMS" -o "${tmpdir}/SHA256SUMS"

expected="$(awk -v f="${tarball}" '$2 == f || $2 == ("*" f) { print $1; exit }' "${tmpdir}/SHA256SUMS")"
if [ -z "${expected}" ]; then
    echo "error: checksum entry for ${tarball} not found in SHA256SUMS" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "${tmpdir}/${tarball}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "${tmpdir}/${tarball}" | awk '{print $1}')"
else
    echo "error: neither sha256sum nor shasum found" >&2
    exit 1
fi

if [ "${actual}" != "${expected}" ]; then
    echo "error: SHA-256 mismatch for ${tarball}" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual:   ${actual}" >&2
    exit 1
fi

tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}"
mkdir -p "${INSTALL_DIR}"

installed=""
for bin in ${TOOLS}; do
    if [ -f "${tmpdir}/${pkg}/bin/${bin}" ]; then
        install -m 755 "${tmpdir}/${pkg}/bin/${bin}" "${INSTALL_DIR}/${bin}"
        installed="${installed} ${bin}"
    else
        echo "warning: unknown tool '${bin}' (skipping)" >&2
    fi
done

echo "Installed${installed} (${tag}) to ${INSTALL_DIR}"
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "Note: add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
