from __future__ import annotations

from typing import Any

import pytest

from scripts.audit_dependencies import problems


def _report(advisory: str, fixes: list[str]) -> dict[str, Any]:
    vulnerability = {"id": advisory, "fix_versions": fixes}
    return {"dependencies": [{"name": "pkg", "version": "1.0", "vulns": [vulnerability]}]}


def test_an_accepted_advisory_with_no_patch_passes() -> None:
    assert problems(_report("CVE-1", []), {"CVE-1": "unused"}) == []


@pytest.mark.parametrize(
    ("advisory", "fixes", "accepted", "expected"),
    [
        ("CVE-1", ["1.1"], {"CVE-1": "unused"}, "upgrade to 1.1"),
        ("CVE-2", [], {}, "no patched release"),
        ("CVE-2", ["1.1"], {}, "upgrade to 1.1"),
    ],
)
def test_other_advisories_fail(
    advisory: str, fixes: list[str], accepted: dict[str, str], expected: str
) -> None:
    (message,) = problems(_report(advisory, fixes), accepted)
    assert expected in message


def test_an_accepted_advisory_that_is_gone_fails() -> None:
    (message,) = problems({"dependencies": []}, {"CVE-1": "unused"})
    assert "no longer reported" in message
