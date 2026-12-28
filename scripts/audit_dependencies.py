"""Fail on every known vulnerability, except the accepted ones that have no patched release.

An accepted advisory fails again when a patched release exists, or when the audit stops reporting
it, so an entry cannot outlive its reason.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

# Advisory id: why this repo is not exposed. Add an entry only with the maintainer's approval.
ACCEPTED = {
    "CVE-2026-92786": "lightgbm: needs a crafted text model; no code here loads one",
    "CVE-2026-137940": "pillow: needs ImageMath, which neither this repo nor matplotlib uses",
}


def problems(report: dict[str, Any], accepted: dict[str, str]) -> list[str]:
    found = {
        vulnerability["id"]: (package, vulnerability["fix_versions"])
        for package in report["dependencies"]
        for vulnerability in package.get("vulns", [])
    }
    messages = []
    for advisory, (package, fixes) in found.items():
        name = f"{package['name']} {package['version']}: {advisory}"
        if fixes:
            messages.append(f"{name}. Fix: upgrade to {' or '.join(fixes)}")
        elif advisory not in accepted:
            messages.append(f"{name} has no patched release. Fix: ask the maintainer")
    messages += [
        f"{advisory} is accepted but no longer reported. Fix: remove it from ACCEPTED"
        for advisory in accepted
        if advisory not in found
    ]
    return messages


def main() -> int:
    requirements = sys.argv[1]
    command = ["pip-audit", "--requirement", requirements, "--no-deps", "--disable-pip"]
    done = subprocess.run(
        [*command, "--progress-spinner", "off", "--format", "json"],
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if not done.stdout:
        return done.returncode or 1
    messages = problems(json.loads(done.stdout), ACCEPTED)
    for message in messages:
        print(message, file=sys.stderr)
    for advisory, reason in ACCEPTED.items():
        print(f"accepted {advisory}: {reason}")
    return 1 if messages else 0


if __name__ == "__main__":
    raise SystemExit(main())
