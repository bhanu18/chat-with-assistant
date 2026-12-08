---
name: memory-management
description: Use when the user shares a lasting fact, when a remembered fact is missing, or before storing a name, preference, project, or someone they mentioned. Covers update_profile, editing /memories/AGENTS.md, and reading /memories/archive.md.
---

# Memory management

- Durable facts for this person are already in the prompt, from `/memories/AGENTS.md`. Use them. Do not look them up with a tool.
- This memory belongs to the person sending the message. A group chat has no personal facts. Do not edit `/memories/AGENTS.md` in a group.
- Name, language, tone, formality, timezone, currency, units, and home place go through `update_profile`. Do not put those in `AGENTS.md`, and do not edit `/memories/profile.json`.
- When the user shares another fact that should remain after the chat is summarized, edit `/memories/AGENTS.md` with `edit_file`. Add it under the right heading.
- The heading "user" is only the person sending the message. Their other preferences and their own projects go there.
- Anyone or anything they mention gets its own heading, a short label such as "mom" or "paul-crm". Do not store that fact under "user".
- After the edit or `update_profile` succeeds, confirm the subject and the fact in one sentence.
- If a fact is not in that file, read `/memories/archive.md`.
