# scripts/oss_cad.py
#
# OSS CAD Suite release picker (shared by install.sh and tests/check_install.py).

from __future__ import annotations

import json
import os
import sys
import urllib.request

DEFAULT_RELEASES_URL = (
    "https://api.github.com/repos/YosysHQ/oss-cad-suite-build/releases?per_page=10"
)

TOKEN_BY_PLATFORM = {
    ("Darwin", "arm64"): "darwin-arm64",
    ("Darwin", "x86_64"): "darwin-x64",
    ("Linux", "x86_64"): "linux-x64",
}


def platform_token(system: str, machine: str) -> str:
    """Map a (uname -s, uname -m) pair to an asset token ('' if unsupported)."""
    return TOKEN_BY_PLATFORM.get((system, machine), "")


def pick_asset(releases: list, token: str) -> str:
    """Return the newest asset URL whose name contains ``token`` and ends in .tgz.

    ``releases`` is the decoded JSON list from the GitHub releases API (newest
    first).  Raises ``ValueError`` when no asset matches."""
    for rel in releases:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            if token in name and name.endswith(".tgz"):
                return asset["browser_download_url"]
    raise ValueError(f"no OSS CAD Suite release asset matching '{token}'")


def fetch_releases(url: str, timeout: int = 30) -> list:
    """GET a releases JSON document (github API, a file:// URL, or raw JSON text)."""
    if url.startswith("file://"):
        with open(url[len("file://"):]) as fh:
            return json.load(fh)
    req = urllib.request.Request(url, headers={"User-Agent": "gatecraft-installer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    token = os.environ.get("OSS_CAD_ASSET") or (argv[0] if argv else "")
    if not token:
        print("usage: OSS_CAD_ASSET=<token> python3 scripts/oss_cad.py", file=sys.stderr)
        return 1
    url = os.environ.get("OSS_CAD_RELEASES_URL", DEFAULT_RELEASES_URL)
    try:
        releases = fetch_releases(url)
        print(pick_asset(releases, token))
        return 0
    except Exception as exc:  # network, parse, or no-match
        print(f"oss_cad.py: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
