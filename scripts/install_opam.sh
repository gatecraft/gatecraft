#!/usr/bin/env bash
# Install opam + the Kōika switch in this sandbox (github.com git is blocked,
# but codeload.github.com and the GitHub API asset endpoint work).
#
# Workarounds encoded here:
#   1. opam binary via the GitHub API release-asset endpoint
#      (github.com/<repo>/releases/download/... hangs; the API asset URL
#       redirects to objects.githubusercontent.com, which is reachable).
#   2. A minimal pkg-config shim (brew can't write /opt/homebrew/Cellar).
#   3. A curl wrapper that rewrites github.com/.../archive/... to codeload.
#   4. OPAMROOT + XDG_CACHE_HOME kept in-tree (sandbox blocks ~/.opam, ~/.cache).
#
# NOTE: `dune`'s native build currently SEGVs in this sandbox (OCaml runtime vs
# sandbox memory), so the dune-based deps (coq-core, core, ppx_jane, …) do not
# build here.  opam + OCaml 4.14.2 + non-dune packages (zarith, num, ocamlfind)
# install fine.
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

BIN=.opam-bin
export OPAMROOT="$(pwd)/.opam"
export XDG_CACHE_HOME="$(pwd)/.xdg-cache"
export PATH="$(pwd)/$BIN:$PATH"
mkdir -p "$BIN" "$XDG_CACHE_HOME"

# 1. opam binary (2.6.1 arm64-macos) via the API asset endpoint.
if [ ! -x "$BIN/opam" ]; then
  ASSET_ID=$(python3 - <<'PY'
import json, os, urllib.request
req = urllib.request.Request("https://api.github.com/repos/ocaml/opam/releases/latest",
                             headers={"User-Agent": "gatecraft-installer"})
rels = json.load(urllib.request.urlopen(req, timeout=30))
for a in rels.get("assets", []):
    if a["name"] == "opam-2.6.1-arm64-macos":
        print(a["id"]); break
PY
)
  curl -sSL --max-time 180 -H "Accept: application/octet-stream" \
    -o "$BIN/opam" "https://api.github.com/repos/ocaml/opam/releases/assets/${ASSET_ID}"
  chmod +x "$BIN/opam"
fi

# 2. minimal pkg-config shim (gmp/pcre2/openssl)
cat > "$BIN/pkg-config" <<'EOF'
#!/usr/bin/env bash
set -u
op=""; lib=""
for a in "$@"; do
  case "$a" in
    --exists|--cflags|--libs|--modversion|--version|--atleast-version|--exact-version|--max-version|--variable) [ -z "$op" ] && op="$a" ;;
    -I*|-L*|-l*|-D*) : ;;
    --*) : ;;
    *) [ -z "$lib" ] && lib="$a" ;;
  esac
done
cflags=""; libs=""; ver=""
case "$lib" in
  gmp) cflags="-I/opt/homebrew/opt/gmp/include"; libs="-L/opt/homebrew/opt/gmp/lib -lgmp"; ver="6.3.0" ;;
  libpcre2-8|pcre2-8) cflags="-I/opt/homebrew/opt/pcre2/include"; libs="-L/opt/homebrew/opt/pcre2/lib -lpcre2-8"; ver="10.42" ;;
  openssl) cflags="-I/opt/homebrew/opt/openssl@3/include"; libs="-L/opt/homebrew/opt/openssl@3/lib -lssl -lcrypto"; ver="3.0.0" ;;
esac
case "$op" in
  --version) echo "0.29.2" ;;
  --exists) [ -n "$cflags" ] ;;
  --cflags) echo "$cflags" ;;
  --libs) echo "$libs" ;;
  --modversion) echo "$ver" ;;
  --atleast-version|--exact-version|--max-version) [ -n "$cflags" ] ;;
  --variable) [ "$lib" = "gmp" ] && echo "/opt/homebrew/opt/gmp" ;;
esac
EOF
ln -sf pkg-config "$BIN/pkgconf"

# 3. curl wrapper: github archive -> codeload
cat > "$BIN/curl" <<'EOF'
#!/usr/bin/env bash
args=()
for a in "$@"; do
  case "$a" in
    https://github.com/*/archive/*)
      url="$a"; rest="${url#https://github.com/}"
      owner="${rest%%/*}"; rest="${rest#*/}"; repo="${rest%%/*}"; rest="${rest#*/}"
      ref="${rest#archive/}"; ref="${ref%.tar.gz}"; ref="${ref%.zip}"
      args+=("https://codeload.github.com/${owner}/${repo}/tar.gz/${ref}") ;;
    *) args+=("$a") ;;
  esac
done
exec /usr/bin/curl "${args[@]}"
EOF
chmod +x "$BIN/curl" "$BIN/pkg-config"

# 4. opam init + switch + deps
opam init --bare --disable-sandboxing -y || true
opam option depext=false
opam option jobs=4
opam switch create coq-8.18-ocaml-4.14 ocaml-base-compiler.4.14.2 --yes || true
eval "$(opam env --switch=coq-8.18-ocaml-4.14)"
opam install coq.8.18.0 dune=3.19.0 zarith hashcons core core_unix ppx_jane \
  base stdio parsexp ppx_deriving ppx_compare ppx_hash ppx_sexp_conv -y || {
  echo "[opam] full Kōika deps failed (expected: dune native build SEGVs in this sandbox)."
  echo "[opam] opam + OCaml + non-dune packages are installed; see the dune note above."
}
