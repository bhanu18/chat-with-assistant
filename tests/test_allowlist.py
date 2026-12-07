from pathlib import Path

from bot.allowlist import Allowlist


def test_allow_deny_and_owners(tmp_path: Path) -> None:
    path = tmp_path / "allowed_users.json"
    al = Allowlist(path, owner_ids={10})

    assert al.is_allowed(10)
    assert not al.is_allowed(20)
    assert al.allow(20) is True
    assert al.allow(20) is False
    assert al.is_allowed(20)

    # Reload from disk
    al2 = Allowlist(path, owner_ids={10})
    assert al2.is_allowed(20)

    assert al2.deny(10) is False
    assert al2.deny(20) is True
    assert not al2.is_allowed(20)
