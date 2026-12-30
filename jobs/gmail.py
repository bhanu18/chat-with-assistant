"""Short-lived pairing and draft approvals. No Google credentials in Redis."""
import hashlib
import json
import secrets
import time

from jobs.store import _client, _key


def pairing_key(code):
    return "gmail:pair:" + hashlib.sha256(code.strip().upper().encode()).hexdigest()


async def issue_code(uid):
    code = secrets.token_hex(6).upper()
    await _client().set(pairing_key(code), str(uid), ex=300)
    return code


def draft_key(uid, chat, ticket):
    return f"gmail:proposal:{uid}:{chat}:{ticket}"


async def propose(uid, run_id, data):
    ticket = secrets.token_hex(16)
    proposal = {**data, "ticket": ticket, "uid": uid, "expires": time.time() + 600}
    serialized = json.dumps(proposal)
    client = _client()
    # A turn may only present one proposal. Never read UI controls from model text.
    if not await client.set(f"gmail:turn:{run_id}", ticket, ex=600, nx=True):
        return False
    await client.set(draft_key(uid, uid, ticket), serialized, ex=600)
    await client.hset(_key(run_id), "gmail_preview", ticket)
    return True


async def pending(uid, ticket):
    raw = await _client().get(draft_key(uid, uid, ticket))
    return json.loads(raw) if raw else None


async def resolve(uid, chat, ticket, save):
    client = _client()
    raw = await client.getdel(draft_key(uid, chat, ticket))
    if not raw:
        return False
    if save:
        data = json.loads(raw)
        ttl = int(data["expires"] - time.time())
        if ttl <= 0:
            return False
        await client.set(f"gmail:approved:{uid}:{ticket}", raw, ex=ttl)
    return True


async def approved(uid, ticket):
    raw = await _client().getdel(f"gmail:approved:{uid}:{ticket}")
    return json.loads(raw) if raw else None
