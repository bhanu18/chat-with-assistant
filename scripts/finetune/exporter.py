"""Only reviewed, account-scoped pairs can enter a local JSONL file."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata
from urllib.parse import unquote

from dotenv import dotenv_values
from filelock import FileLock

from .history import ReviewError, messages, private_threads, recent_pairs

# Match credential names without treating TOKENIZER_MODE or MAX_TOKENS as secrets.
_CREDENTIAL_NAME = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|KEY|APIKEY|REDIS_URL)$", re.I)

# Reject the whole example. Substituting placeholders can silently change the
# question, the correct answer, or both. Manual review is still required.
_SENSITIVE = re.compile(r"""
    @ | (?:https?|ftp|tg|file|rediss?|postgres(?:ql)?|mysql):// | \b(?:www\.|t\.me/|telegram\.me/)
    | \b(?:bearer|authorization|password|passwd|passphrase|secret|credentials?|cookie|otp)\b
    | (?:api|private|access|session|auth|bot|client|lm|refresh)[ _-]*(?:key|token|secret)
    | \b(?:token|pin|pwd|key|login|username)\s*["']?\s*(?:[:=]|\bis\b)
    | [a-z0-9_]+_(?:token|password|secret|key)\b | \b(?:auth|token|pwd)\s+\S{4,}
    | (?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|lsv2_|AKIA|eyJ)[\w.-]{5,}
    | -----BEGIN | [a-z0-9_+/=-]{32,} | \d{5,} | (?:\d[\s().+-]*){7}
    | \b(?:\d{1,3}\.){3}\d{1,3}\b | \b(?:[0-9a-f]{1,4}:){3}
    | (?:[a-z]:[\\/]|/(?:users|home)/) | \b(?:user|chat|telegram|account|session)[ _-]*id\b
    | \b(?:call\s+me|i\s+live|(?:my|your|his|her|their)\s+(?:full\s+)?(?:name|address|phone|email|number|birthday)|passport|ssn)\b
    | \b(?:i\s+am|i['’]m|this\s+is|hi|hello|dear)\s+(?-i:[A-Z][a-z]{1,30})\b
    | \b\d{1,4}\s+(?:[\w.-]+\s+){1,4}(?:st|street|rd|road|lane|ave|avenue|drive|blvd)\b
    | \b(?:name|address|username|phone|email|dob|location|id)\s*["']?\s*[:=]
    | </?(?:think|analysis|reasoning|tool_call|tool_response)\b | reasoning_content | data:\S*;base64
""", re.I | re.X)


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:16]


def _private(value: str, protected: set[str]) -> bool:
    text = unicodedata.normalize("NFKC", unquote(value))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return bool(_SENSITIVE.search(text)) or any(s in value or s in text for s in protected)


def _line(question: str, answer: str) -> str:
    return json.dumps({"messages": [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]}, ensure_ascii=False, separators=(",", ":"))


def _read_file(path: Path, protected: set[str]) -> list[str]:
    if not path.exists():
        return []
    lines = []
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                user, assistant = record["messages"]
                q, a = user["content"], assistant["content"]
                if (not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip()
                        or record != json.loads(_line(q, a)) or _private(q, protected) or _private(a, protected)):
                    raise ValueError
                lines.append(_line(q, a))
    except (ValueError, KeyError, TypeError) as exc:
        raise ReviewError("The saved file failed validation. Inspect it locally before continuing.") from exc
    return lines


def _replace(path: Path, lines: list[str]) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            delete=False) as output:
        tmp = Path(output.name)
        try:
            for line in lines:
                output.write(line + "\n")
            output.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class Exporter:
    def __init__(self, folder: Path, limit: int = 20):
        if not 1 <= limit <= 100:
            raise ReviewError("Choose between 1 and 100 recent inputs.")
        self.folder = folder
        self.limit = limit
        self.accounts = {_digest("telegram:" + t): t for t in private_threads(folder)}
        self.protected = set(self.accounts.values())
        # Cover local overrides as well as values from the project's .env.
        for env in (os.environ, dotenv_values(Path(__file__).resolve().parents[2] / ".env")):
            for name, value in env.items():
                if not value or not value.strip():
                    continue
                if _CREDENTIAL_NAME.search(name):
                    self.protected.add(value.strip())
                if name == "OWNER_TELEGRAM_IDS":
                    self.protected.update(item.strip() for item in value.split(",") if item.strip())

    def labels(self) -> dict[str, str]:
        labels = {}
        groups = defaultdict(list)
        for key, thread in self.accounts.items():
            suffix = thread[-4:] if len(thread) > 4 else key[:4]
            labels[key] = f"Private chat •••• {suffix}"
            groups[suffix].append(key)

        for keys in groups.values():
            if len(keys) < 2:
                continue
            width = 4
            while len({key[:width] for key in keys}) < len(keys):
                width += 1
            for key in keys:
                labels[key] += f" ({key[:width]})"
        return labels

    def review(self, account: str, action: str = "preview", keys: list[str] | None = None) -> dict:
        if account not in self.accounts:
            raise ReviewError("Select a private chat.")
        if action not in ("preview", "export", "remove"):
            raise ReviewError("Unknown review action.")
        thread = self.accounts[account]
        path = self.folder / "fine-tuning" / f"{account}.jsonl"
        if path.parent.is_symlink() or path.parent.is_junction() or path.is_symlink():
            raise ReviewError("The export location must be a local directory and regular file.")

        # Never trust text, paths or list positions from a client. Rebuild the
        # candidates at save time so a changed turn cannot inherit approval.
        pairs = recent_pairs(messages(self.folder, thread), self.limit)

        def indexed(lines: Iterable[str]) -> dict[str, str]:
            result = {}
            for line in lines:
                key = _digest(account + line)
                # Reinsertion keeps the last occurrence in chronological order.
                result.pop(key, None)
                result[key] = line
            return result

        candidates = indexed(_line(q, a) for q, a in pairs
                             if not _private(q, self.protected) and not _private(a, self.protected))
        if action == "preview":
            saved = indexed(_read_file(path, self.protected))
        else:
            if not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
                raise ReviewError("Select examples first.")
            selected = set(keys)
            if action == "export" and not selected <= candidates.keys():
                raise ReviewError("Selection expired. Refresh and review the examples again.")
            path.parent.mkdir(mode=0o700, exist_ok=True)
            with FileLock(str(path.with_suffix(".lock")), timeout=5):
                saved = indexed(_read_file(path, self.protected))
                if action == "export":
                    saved.update((k, line) for k, line in candidates.items() if k in selected)
                elif selected <= saved.keys():
                    for key in selected:
                        saved.pop(key)
                else:
                    raise ReviewError("Saved examples changed. Refresh the list.")
                _replace(path, list(saved.values()))

        remaining = {k: v for k, v in candidates.items() if k not in saved}
        return {"recent": remaining, "saved": saved, "limit": self.limit,
                "file": path.relative_to(self.folder).as_posix()}
