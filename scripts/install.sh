#!/bin/sh
# Install the native `sculta` CLI and `sculta-mcp` server from the latest GitHub Release.
# Linux (x86_64, aarch64; static musl) and macOS (Apple Silicon, Intel).
#
#   curl -fsSL https://raw.githubusercontent.com/wrong-nebula/sculta/main/scripts/install.sh | sh
#
# Env: SCULTA_VERSION=v0.5.0 (default: latest), SCULTA_INSTALL_DIR (default: ~/.local/bin).
# Windows: use scripts/install.ps1. Anywhere with Node 18+: `npx -y sculta-3d`.
set -eu

REPO="wrong-nebula/sculta"
VERSION="${SCULTA_VERSION:-latest}"
DIR="${SCULTA_INSTALL_DIR:-$HOME/.local/bin}"

os=$(uname -s)
arch=$(uname -m)
case "$arch" in
  x86_64|amd64) arch=x86_64 ;;
  arm64|aarch64) arch=aarch64 ;;
  *) echo "sculta: unsupported CPU '$arch'; use 'npx -y sculta-3d' instead" >&2; exit 1 ;;
esac
case "$os" in
  Linux) asset="sculta-linux-$arch-musl.tar.gz" ;;
  Darwin) asset="sculta-macos-$arch.tar.gz" ;;
  *) echo "sculta: unsupported OS '$os'; on Windows run scripts/install.ps1, or use 'npx -y sculta-3d'" >&2; exit 1 ;;
esac

if [ "$VERSION" = latest ]; then
  url="https://github.com/$REPO/releases/latest/download/$asset"
else
  url="https://github.com/$REPO/releases/download/$VERSION/$asset"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "sculta: downloading $url"
download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$1" -o "$2"
  else
    wget -qO "$2" "$1"
  fi
}
download "$url" "$tmp/$asset"
download "${url%.tar.gz}.sha256" "$tmp/checksums"
expected=$(awk -v name="$asset" '$2 == name { print $1 }' "$tmp/checksums")
if command -v sha256sum >/dev/null 2>&1; then
  digest=$(sha256sum "$tmp/$asset")
else
  digest=$(shasum -a 256 "$tmp/$asset")
fi
if [ -z "$expected" ] || [ "$expected" != "${digest%% *}" ]; then
  echo "sculta: SHA-256 verification failed for $asset" >&2
  exit 1
fi
tar -xzf "$tmp/$asset" -C "$tmp" sculta sculta-mcp
mkdir -p "$DIR"
for bin in sculta sculta-mcp; do
  install -m 0755 "$tmp/$bin" "$DIR/$bin"
  echo "sculta: installed $DIR/$bin"
done

"$DIR/sculta" --version
case ":$PATH:" in
  *":$DIR:"*) ;;
  *) echo "sculta: add $DIR to your PATH, e.g.  export PATH=\"$DIR:\$PATH\"" ;;
esac
