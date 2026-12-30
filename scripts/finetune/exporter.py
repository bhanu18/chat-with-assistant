"""Only reviewed, account-scoped pairs can enter a local JSONL file."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
import unicodedata
from urllib.parse import unquote

from dotenv import dotenv_values
from filelock import FileLock
from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.reply import TelegramReply
from agents.tool_selector import ToolSelector
from tools.clock import get_current_time
from tools.code import async_run_code
from tools.common import json_tool
from tools.lookup import get_exchange_rate, get_weather, web_search
from tools.profile import update_profile
from tools.reminders import cancel_reminder, list_reminders, set_reminder

from .history import ReviewError, messages, private_threads, recent_pairs, recent_trajectories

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

# Same checks as _SENSITIVE, except ordinary http(s) URLs may appear in tool traffic.
_SENSITIVE_TOOL = re.compile(r"""
    @ | (?:ftp|tg|file|rediss?|postgres(?:ql)?|mysql):// | \b(?:www\.|t\.me/|telegram\.me/)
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

# Scan URL internals for secrets and PII, while allowing ordinary hosts, handles, dates, and query fields.
_SENSITIVE_URL = re.compile(r"""
    \b(?:t\.me/|telegram\.me/)
    | \b(?:bearer|authorization|password|passwd|passphrase|secret|credentials?|cookie|otp)\b
    | (?:api|private|access|session|auth|bot|client|lm|refresh)[ _-]*(?:key|token|secret)
    | \b(?:token|pin|pwd|key|login|username)\s*["']?\s*(?:[:=]|\bis\b)
    | [a-z0-9_]+_(?:token|password|secret|key)\b | \b(?:auth|token|pwd)\s+\S{4,}
    | (?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|lsv2_|AKIA|eyJ)[\w.-]{5,}
    | -----BEGIN | (?:\+\d(?:[\s().-]*\d){6,}|\b(?:\d[\s().-]*){9,}\d\b)
    | \b(?:\d{1,3}\.){3}\d{1,3}\b | [a-z]:[\\/]
    | \b(?:user|chat|telegram|account|session)[ _-]*id\b
    | \b(?:address|phone|email|dob)\s*["']?\s*[:=]
    | </?(?:think|analysis|reasoning|tool_call|tool_response)\b | reasoning_content | data:\S*;base64
""", re.I | re.X)
_EMAIL = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)

_HTTP_URL = re.compile(r"https?://[^\s\"'<>]+", re.I)
_URL_TOOLS = frozenset({
    "web_search", "search_web", "read_web_page",
    "firecrawl_search", "firecrawl_scrape", "firecrawl_map", "firecrawl_crawl",
})
_MAX_TRAJECTORY_TOKENS = 2048
_PROJECT = Path(__file__).resolve().parents[2]


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:16]


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", unquote(value))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _private(value: str, protected: set[str]) -> bool:
    text = _normalize(value)
    return bool(_SENSITIVE.search(text)) or any(s in value or s in text for s in protected)


def _has_userinfo(url: str) -> bool:
    body = re.sub(r"^https?://", "", url, count=1, flags=re.I)
    prefix = _normalize(body.split("/", 1)[0])
    authority = re.split(r"[?#]", prefix, maxsplit=1)[0]
    if "@" in authority:
        return True
    # After a decoded ? or #, @ is a handle only when introduced by ?, #, =, or &.
    return any(index == 0 or prefix[index - 1] not in "?#=&" for index, char in enumerate(prefix) if char == "@")


def _check_url(url: str, protected: set[str]) -> bool:
    if _has_userinfo(url):
        return True
    text = _normalize(url)
    body = re.sub(r"^https?://", "", text, count=1, flags=re.I)
    scanned = re.sub(r"https?://", "", body, flags=re.I)
    return bool(_EMAIL.search(body) or _SENSITIVE_URL.search(scanned)
                or any(s in url or s in text for s in protected))


def _private_url(url: str, protected: set[str]) -> bool:
    if _check_url(url, protected):
        return True
    for source in (url, _normalize(url)):
        scheme = source.lower().find("://")
        nested = source[scheme + 3:] if scheme >= 0 else source
        if any(_check_url(match.group(0), protected) for match in _HTTP_URL.finditer(nested)):
            return True
    return False


def _private_tool(value: str, protected: set[str]) -> bool:
    text = _normalize(value)
    if any(s in value or s in text for s in protected):
        return True
    if any(_private_url(match.group(0), protected)
           for source in (value, text) for match in _HTTP_URL.finditer(source)):
        return True
    return bool(_SENSITIVE_TOOL.search(_HTTP_URL.sub(" ", text)))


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


def _instruction() -> str:
    return (_PROJECT / "instruction.md").read_text(encoding="utf-8")


def _schema_from_function(fn, name: str, description: str) -> dict:
    fn.__name__ = name
    fn.__doc__ = description
    return convert_to_openai_tool(fn)


@lru_cache(maxsize=1)
def _tool_catalog() -> dict[str, dict]:
    catalog = {"TelegramReply": convert_to_openai_tool(TelegramReply)}
    for fn in (async_run_code, web_search, get_weather, get_exchange_rate, get_current_time,
               set_reminder, list_reminders, cancel_reminder, update_profile):
        wrapped = json_tool(fn)
        catalog[getattr(wrapped, "__name__", fn.__name__)] = convert_to_openai_tool(wrapped)

    def search_web(query: str, limit: int = 5) -> str:
        return ""

    def read_web_page(url: str) -> str:
        return ""

    def discover_tools(query: str) -> str:
        return ""

    def retrieve_tool_result(artifact_id: str, query: str = "", offset: int = 0,
                             limit: int = 30, character_offset: int = 0) -> str:
        return ""

    def search_conversation_history(query: str, limit: int = 5, max_tokens: int = 2000) -> str:
        return ""

    def compact_conversation() -> str:
        return ""

    catalog["search_web"] = _schema_from_function(
        search_web, "search_web",
        "Search the web with Firecrawl; returns titles, URLs, and excerpts. Use discovery for advanced Firecrawl options.")
    catalog["read_web_page"] = _schema_from_function(
        read_web_page, "read_web_page",
        "Read the main text of a web page. Use discovery for advanced Firecrawl options.")
    catalog["discover_tools"] = _schema_from_function(
        discover_tools, "discover_tools",
        "Find additional configured tools by capability or exact name, for the next model round.")
    catalog["retrieve_tool_result"] = _schema_from_function(
        retrieve_tool_result, "retrieve_tool_result",
        "Read a bounded exact excerpt from this chat's saved tool result. Offsets are zero-based.")
    catalog["search_conversation_history"] = _schema_from_function(
        search_conversation_history, "search_conversation_history",
        "Search only this chat's earlier conversation and return bounded excerpts with message IDs.")
    catalog["compact_conversation"] = _schema_from_function(
        compact_conversation, "compact_conversation",
        "Request safe compaction of completed turns before the next inference call.")

    try:
        from deepagents.backends import StateBackend
        from deepagents.middleware.filesystem import FilesystemMiddleware
        middleware = FilesystemMiddleware(backend=StateBackend(), tool_token_limit_before_evict=None,
                                          human_message_token_limit_before_evict=None)
        for tool in middleware.tools:
            if tool.name != "execute":
                catalog[tool.name] = convert_to_openai_tool(tool)
    except Exception:
        pass

    catalog["firecrawl_search"] = {
        "type": "function",
        "function": {
            "name": "firecrawl_search",
            "description": "Search the web with Firecrawl.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string"}, "limit": {"type": "integer"},
            }, "required": ["query"]},
        },
    }
    catalog["firecrawl_scrape"] = {
        "type": "function",
        "function": {
            "name": "firecrawl_scrape",
            "description": "Scrape a web page with Firecrawl.",
            "parameters": {"type": "object", "properties": {
                "url": {"type": "string"},
                "formats": {"type": "array", "items": {"type": "string"}},
                "onlyMainContent": {"type": "boolean"},
            }, "required": ["url"]},
        },
    }
    catalog["firecrawl_map"] = {
        "type": "function",
        "function": {
            "name": "firecrawl_map",
            "description": "Map URLs on a site with Firecrawl.",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
        },
    }
    catalog["firecrawl_crawl"] = {
        "type": "function",
        "function": {
            "name": "firecrawl_crawl",
            "description": "Crawl a site with Firecrawl.",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
        },
    }
    catalog["firecrawl_check_crawl_status"] = {
        "type": "function",
        "function": {
            "name": "firecrawl_check_crawl_status",
            "description": "Check a Firecrawl crawl job.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
        },
    }
    return catalog


def _fallback_schema(name: str, args: dict | None = None) -> dict:
    properties = {key: {"type": "string"} for key in (args or {})}
    return {"type": "function", "function": {
        "name": name, "description": name,
        "parameters": {"type": "object", "properties": properties},
    }}


def _selected_tools(question: str, used: list[str], body: list[dict]) -> list[dict]:
    catalog = _tool_catalog()
    chosen = ToolSelector().select_tools(question, [], list(catalog.values()), token_budget=10_000)
    names = ["TelegramReply"]
    for tool in chosen:
        name = tool.get("function", tool).get("name", "")
        if name and name not in names:
            names.append(name)
    observed: dict[str, dict] = {}
    for message in body:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = function.get("name")
            if not name:
                continue
            if name not in names:
                names.append(name)
            try:
                args = json.loads(function.get("arguments") or "{}")
            except ValueError:
                args = {}
            if isinstance(args, dict):
                observed[name] = args
    for name in used:
        if name not in names:
            names.append(name)
    return [catalog[name] if name in catalog else _fallback_schema(name, observed.get(name)) for name in names]


def _trajectory_record(question: str, body: list[dict], used: list[str]) -> dict:
    return {
        "messages": [{"role": "system", "content": _instruction()},
                     {"role": "user", "content": question}, *body],
        "tools": _selected_tools(question, used, body),
    }


def _trajectory_line(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def _token_count(record: dict) -> int:
    text = _trajectory_line(record)
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return math.ceil(len(text) / 4)


def _trajectory_private(record: dict, protected: set[str]) -> bool:
    for message in record.get("messages") or []:
        role = message.get("role")
        if role == "system":
            continue
        if role == "user":
            if not isinstance(message.get("content"), str) or _private(message["content"], protected):
                return True
            continue
        if role == "assistant":
            content = message.get("content") or ""
            if content and (not isinstance(content, str) or _private(content, protected)):
                return True
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if not isinstance(arguments, str):
                    return True
                checker = _private_tool if function.get("name") in _URL_TOOLS else _private
                if checker(arguments, protected):
                    return True
            continue
        if role == "tool":
            content = message.get("content")
            if not isinstance(content, str) or _private_tool(content, protected):
                return True
            continue
        return True
    return False


def _valid_trajectory(record: object, protected: set[str]) -> dict:
    if not isinstance(record, dict) or set(record) != {"messages", "tools"}:
        raise ValueError
    messages_, tools = record["messages"], record["tools"]
    if (not isinstance(messages_, list) or len(messages_) < 3 or not isinstance(tools, list) or not tools
            or messages_[0] != {"role": "system", "content": _instruction()}
            or messages_[1].get("role") != "user" or not isinstance(messages_[1].get("content"), str)
            or not messages_[1]["content"].strip() or _trajectory_private(record, protected)
            or record != json.loads(_trajectory_line(record))):
        raise ValueError
    return record


def _read_trajectories(paths: list[Path], protected: set[str]) -> list[str]:
    lines = []
    try:
        for path in paths:
            if not path.exists():
                continue
            if path.is_symlink() or path.is_junction():
                raise ReviewError("The export location must be a local directory and regular file.")
            with path.open(encoding="utf-8") as source:
                for line in source:
                    record = _valid_trajectory(json.loads(line), protected)
                    lines.append(_trajectory_line(record))
    except ReviewError:
        raise
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ReviewError("The saved file failed validation. Inspect it locally before continuing.") from exc
    return lines


def _split_saved(saved: dict[str, str], eval_split: float, seed: int) -> tuple[list[str], list[str]]:
    keys = list(saved)
    if eval_split <= 0 or not keys:
        return [saved[key] for key in keys], []
    shuffled = sorted(saved)
    random.Random(seed).shuffle(shuffled)
    n_eval = int(round(len(shuffled) * eval_split))
    if len(shuffled) >= 2:
        n_eval = min(len(shuffled) - 1, max(1, n_eval))
    else:
        n_eval = 0
    held = set(shuffled[:n_eval])
    train = [saved[key] for key in keys if key not in held]
    evaluation = [saved[key] for key in keys if key in held]
    return train, evaluation


def _safe_export_path(path: Path) -> None:
    if path.parent.is_symlink() or path.parent.is_junction() or path.is_symlink():
        raise ReviewError("The export location must be a local directory and regular file.")
    if path.parent.parent.exists() and (path.parent.parent.is_symlink() or path.parent.parent.is_junction()):
        raise ReviewError("The export location must be a local directory and regular file.")


class Exporter:
    def __init__(self, folder: Path, limit: int = 20, *, export_format: str = "pairs",
                 max_tool_chars: int = 800, eval_split: float = 0.2, seed: int = 0):
        if export_format not in ("pairs", "trajectory"):
            raise ReviewError("Choose --format pairs or --format trajectory.")
        if export_format == "pairs":
            if not 1 <= limit <= 100:
                raise ReviewError("Choose between 1 and 100 recent inputs.")
        else:
            if limit < 0:
                raise ReviewError("Choose 0 or more recent inputs.")
            if max_tool_chars < 1:
                raise ReviewError("Choose a positive tool-output character limit.")
            if not 0 <= eval_split < 1:
                raise ReviewError("Choose an eval split from 0 up to but not including 1.")
        self.folder = folder
        self.limit = limit
        self.export_format = export_format
        self.max_tool_chars = max_tool_chars
        self.eval_split = eval_split
        self.seed = seed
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

    def _trajectory_paths(self, account: str) -> tuple[Path, list[Path], list[Path]]:
        root = self.folder / "fine-tuning" / "trajectories"
        if self.eval_split <= 0:
            current = [root / f"{account}.jsonl"]
        else:
            current = [root / f"{account}.train.jsonl", root / f"{account}.eval.jsonl"]
        known = [root / f"{account}.jsonl", root / f"{account}.train.jsonl", root / f"{account}.eval.jsonl"]
        return root, current, known

    def review_trajectories(self, account: str, action: str = "preview",
                            keys: list[str] | None = None, export_all: bool = False) -> dict:
        if account not in self.accounts:
            raise ReviewError("Select a private chat.")
        if action not in ("preview", "export"):
            raise ReviewError("Unknown review action.")
        thread = self.accounts[account]
        root, current, known = self._trajectory_paths(account)
        if root.exists() and (root.is_symlink() or root.is_junction() or not root.is_dir()):
            raise ReviewError("The export location must be a local directory and regular file.")
        for path in [root / "placeholder", *known]:
            _safe_export_path(path)

        counts = {}
        extracted = recent_trajectories(messages(self.folder, thread), self.limit, self.max_tool_chars, counts=counts)

        def indexed(lines: Iterable[str]) -> dict[str, str]:
            result = {}
            for line in lines:
                key = _digest(account + line)
                result.pop(key, None)
                result[key] = line
            return result

        candidates = {}
        skipped_private = counts["gmail"]
        skipped_tokens = 0
        for question, body, used in extracted:
            record = _trajectory_record(question, body, used)
            if _trajectory_private(record, self.protected):
                skipped_private += 1
                continue
            if _token_count(record) > _MAX_TRAJECTORY_TOKENS:
                skipped_tokens += 1
                continue
            line = _trajectory_line(record)
            key = _digest(account + line)
            candidates.pop(key, None)
            candidates[key] = line

        display = current[0].relative_to(self.folder).as_posix()
        if action == "preview":
            saved = indexed(_read_trajectories(known, self.protected))
        else:
            if export_all:
                selected = set(candidates)
                if not selected:
                    raise ReviewError("Select examples first.")
            elif not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
                raise ReviewError("Select examples first.")
            else:
                selected = set(keys)
            if not selected <= candidates.keys():
                raise ReviewError("Selection expired. Refresh and review the examples again.")
            (self.folder / "fine-tuning").mkdir(mode=0o700, exist_ok=True)
            root.mkdir(mode=0o700, exist_ok=True)
            with FileLock(str(root / f"{account}.lock"), timeout=5):
                saved = indexed(_read_trajectories(known, self.protected))
                saved.update((k, line) for k, line in candidates.items() if k in selected)
                train, evaluation = _split_saved(saved, self.eval_split, self.seed)
                if self.eval_split <= 0:
                    _replace(current[0], train)
                else:
                    _replace(current[0], train)
                    _replace(current[1], evaluation)
                for path in known:
                    if path not in current and path.exists() and not path.is_symlink():
                        path.unlink()

        remaining = {k: v for k, v in candidates.items() if k not in saved}
        summaries = {}
        for key, line in remaining.items():
            record = json.loads(line)
            summaries[key] = {
                "messages": len(record["messages"]),
                "tools": len(record["tools"]),
                "tokens": _token_count(record),
            }
        files = [path.relative_to(self.folder).as_posix() for path in current]
        return {"recent": remaining, "saved": saved, "limit": self.limit, "file": display,
                "files": files, "summaries": summaries, "skipped_private": skipped_private,
                "skipped_tokens": skipped_tokens}
