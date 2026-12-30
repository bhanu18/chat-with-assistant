# Telegram assistant

Private local Telegram bot. Each Telegram chat keeps its recent messages in `data/checkpoints.sqlite`. Facts that should outlive that window persist in `data/memory.sqlite` as `/memories/AGENTS.md`, one file per Telegram user. The model is whatever the configured OpenAI-compatible server is serving. Tools run in the worker, not in the Telegram process.

`README.md` covers setup and usage for the Redis queue, host worker, and Telegram process. This file records implementation contracts.

## Layout

```
chat-with-agent/
  main.py              # Telegram lifecycle and process entry
  telegram_handlers/   # command, message, media, reaction handlers and registration
  telegram_helpers/    # access checks, uploads, media, replies, reminders, prompts, voice
  agents/              # OpenAI-compatible client and the agent call
  model/               # shared dataclasses: ChatContext and Turn
  workers/queue.py     # takes a run id from Redis and asks the model
  jobs/                # Redis job submission, status, cancellation, and result polling
  docker/              # app and Redis images; docker compose up -d --build
  configs/             # env loading and limits. load_config() is what main calls
  tools/               # every tool the bot gives the model
  logger/tool_log.py   # log_call wrapper and the tool_calls.jsonl writer. Not a tool.
  data/memory.sqlite  # durable facts. One /memories/AGENTS.md and /profile.json per Telegram user. Generic rules for chats that are not private. Gitignored with data/
  data/memory.json     # seeds the owner's AGENTS.md when that file and the old shared file are both missing. An unreadable file is retried next start. Not written again.
  data/checkpoints.sqlite  # short-term memory. One thread per Telegram chat.
  data/recent.json     # last 40 message texts per chat, for reactions. Kept across restarts.
  data/reminders.json  # pending and finished one-shot reminders
  logs/tool_calls.jsonl  # one JSON line per tool call
  data/sandbox/        # working directory for run_code
  data/allowed_users.json
  instruction.md      # short core prompt, loaded by SYSTEM_PROMPT_FILE. Ships with the bot.
  skills/              # procedures the model reads with read_file when a skill description matches.
  .env                 # secrets. Never print the tokens.
  postman/             # local Postman collection for /v1/models and /v1/chat/completions

../assitant-mcp/main.py   # MCP server and llama.cpp. The bot does not import it.
  data/memory/<app>.json  # MCP callers only. One file per MEMORY_APP. The bot does not read these.
```

The bot's tools live in `tools/`. The worker calls `load_tools` and passes that list to the agent. `assitant-mcp` is a separate process for the other clients. Telegram helpers live in `telegram_helpers/`. Access checks are in `allowlist.py`, file downloads in `uploads.py`, media answer preparation in `media.py`, queued reply handling and the shared `BUSY_CHATS` set in `replies.py`, and reminder delivery in `reminders.py`. `telegram_handlers/` contains command, message, media, and reaction handlers and their registration. `main.py` keeps startup/shutdown and calls `register_handlers`. These helpers are not given to the model.

The core prompt lives only in this project, in `instruction.md`. Detailed procedures live under `skills/` (`memory-management`, `reminders`, `interaction-handling`, `reasoning-verification`, `tools-usage`). `SkillsMiddleware` lists on-demand skills for `read_file`. The worker loads `reasoning-verification` at startup and omits it from the catalog. `ToolSelector` matches the current user text for mathematical, logical, analytical, algorithmic and constraint-based tasks. `ContextManager` includes the skill in the system prompt before counting tokens only on matching rounds. Verification uses the current inference and generation budget. Finalization skips the skill and reports only verified findings and unresolved conclusions. Do not paste those procedures back into `instruction.md`. The MCP project is tools only. Do not put a second copy of the prompt there.

Run `docker compose up -d --build` for the bot, worker, and Redis. Both Python services use `docker/app/Dockerfile`, share the host data directory and top-level logs, and wait for Redis health. Stop host bot/worker processes first; use one worker and one Telegram polling process. `DOCKER_MODEL_BASE_URL` selects the host model endpoint (default `http://host.docker.internal:1234`); the model must listen on an interface reachable from containers. Compose overrides Redis with `redis://redis:6379/0`, data with `/app/data`, and the prompt with `/app/instruction.md`. For host development, start only Redis and run the two Python processes manually.

## Model call

`agents/agent.py` calls Deep Agents `create_deep_agent`. `agents/model_client.py` builds the `ChatOpenAI` client:

- `base_url` is `LLAMA_CPP_BASE_URL` plus `/v1` when it is missing (`http://127.0.0.1:1234/v1`)
- `api_key` is `LM_API_TOKEN`, sent as `Authorization: Bearer`
- `use_responses_api=False` so the call stays on `/v1/chat/completions`
- Task-specific generation settings from `configs/context.py`: general/research/summarization use 4096 completion tokens, reasoning/coding use 8192. Task environment overrides take precedence over legacy global overrides. Only one completion-limit parameter is sent.
- `recursion_limit` counts every graph node, not a model call plus a tool call. `prediction_recursion_limit` sizes it for `MAX_PREDICTION_ROUNDS` lookups (16) and one `TelegramReply`: `before_agent` nodes once, each model pass runs every `before_model` node plus the model, each lookup runs the tools node, then `after_agent` once. The limit is calculated from the installed graph's middleware nodes, with one extra tick to see that the turn is finished. The reply tool is handled inside the model node and does not take a tools step.
- `checkpointer` is `AsyncSqliteSaver` on `data/checkpoints.sqlite`, opened for the life of the worker loop
- `store` is `AsyncSqliteStore` on `data/memory.sqlite`, a different file. `await store.setup()` runs once at startup
- one worker, so the Redis list is the lock. A run has 1800 seconds. The bot waits 60 seconds longer so it can show the worker's answer or error instead of cancelling a turn that is still finishing

The worker calls `models.list()` at startup and exits if that server has no model, or if several are loaded and none has `LLAMA_CPP_MODEL` as its id or alias. One loaded model is used when llama.cpp lists a GGUF path that contains that name or the quant after `:`. Context length is a model-server load setting. This bot does not send it.

The bot does not stream tokens. It submits the chat, reacts to the incoming message, and polls the run every half second. The worker claims a run only while it is still queued, calls `ainvoke`, and writes the full answer. An empty queue returns after 5 seconds. The Redis read timeout is longer than that, so the wait does not stop the worker. A run that is still queued when the cap hits means the worker is not running. The bot then marks it cancelled and drops the request body. The hash expires after one hour from the moment it is created, and again when the worker claims it. A run already inside `ainvoke` is left to finish, and its answer is not written if the bot has cancelled it.

Qwen's think step arrives as `reasoning_content` on both streamed chunks and the finished chat message. `agents/model_client.py` keeps that field on the assistant tool-call message and sends it back. Without it, the next turn stops with an empty reply even though the tool ran. The final answer is a `TelegramReply` tool call (`agents/reply.py`), passed as `ToolStrategy` so a local OpenAI-compatible server is not asked for `json_schema`. The worker renders that object into plain text: a price row is a bullet with the amount on the next line. The checkpointer is allowed to store `Line`, `Block`, and `TelegramReply`, so the next message in that chat can load the saved reply. If the model never calls the tool, the reply is the last assistant message. `LM_API_TOKEN` supplies the model server authentication token. Never log or echo it, or the Telegram bot token.

Truncated generations can leave invalid tool calls in checkpoint history (for example, arguments containing only `{`). Before a model call, `agents/agent.py` removes those invalid calls and their matching tool results, preserving valid calls, message IDs, and reasoning. `agents/model_client.py` also filters malformed arguments from the outgoing request so llama.cpp cannot reject replayed history with a JSON parse error. Arguments are never guessed and discarded calls are not executed. Regression coverage is in `tests/test_tool_history.py`.

## Sessions and memory

Each Telegram chat is one thread. `complete_chat` sends only the new user message and passes `thread_id` as the chat id. `AsyncSqliteSaver` in the worker loads and stores the thread in `data/checkpoints.sqlite`. Restarting the worker does not clear it. Two chats do not share a thread. The Telegram process does not open this file.

`complete_chat` also passes a `ChatContext` with that chat id, the sender's user id, whether the chat is private, and timezone `Asia/Bangkok` unless that person's profile sets another. A dynamic prompt appends the chat id, the timezone, today's local date and weekday, and the profile fields that are set. The date stays the same for a calendar day so llama.cpp can reuse the KV prefix cache. Exact clock time comes from `get_current_time`, not from the prompt. A chat that is not private gets the chat id and `Asia/Bangkok`, and no profile. `instruction.md` stays the role prompt in front of the Deep Agents prompt. `/skills/` is a filesystem route on the same composite backend as `/memories/`, rooted at the project's `skills/` directory. Memory writes stay on the SQLite store. The Redis run stores `user_id` and `private` beside `chat_id`. The checkpointer thread id stays the chat id.

`ContextManager` runs after prompt injection on every model round; the client's HTTP hook checks the final serialized body as well. Full checkpoint messages remain unchanged by context reduction. Earlier media and completed-turn reasoning are omitted only from the inference copy; active tool reasoning stays. `ToolResultProcessor` stores full results in thread-local `/large_tool_results/` files and bounds previews to 1500 tokens by default, up to 3000 for code/file results, with 8000 aggregate active-result tokens. IDs remain unchanged. `ToolSelector` exposes relevant schemas; `discover_tools` enables additional configured schemas for the current turn without changing permissions. Small Firecrawl wrappers coexist with the original tools.

`HistoryCompactor` stores incremental summaries using the existing summary-event checkpoint fields, preserving current requests and active tool sequences. Pressure is relative to the prompt allowance: historical tool reduction at 70%, automatic compaction at 80%, aggressive history reduction at 90%. Recent-history and summary targets are 3000 and 2000 tokens. Summary inputs are bounded chunks; failure returns explicitly partial source excerpts. `search_conversation_history` and `retrieve_tool_result` derive their chat scope from runtime. Archive reads are bounded and never recursively expanded. Memory files are still reloaded each turn; the prompt retains storage rules and relevant fact sections with pointers to omitted facts.

`LLAMA_CPP_CONTEXT_TOKENS` defaults to 32768 and must match the loaded server window. The default prompt allowance is 23552: context minus max(8192, selected completion allowance) minus 1024 safety tokens. `/apply-template` plus `/tokenize` counts rendered text when supported; otherwise the worker uses labelled conservative byte/BPE estimates. Media counts remain estimates. One strictly smaller inference retry is allowed on overflow, without replaying tools; irreducible requests are rejected. Empty length-limited responses remain explicit errors. Context logs contain counts and timings, not private payloads. See `docs/context-management.md` for environment settings and benchmarking.

`data/memory.sqlite` is the durable fact store. A private chat uses namespace `("telegram", "<user id>")`, so that person's private chats share one `/memories/AGENTS.md` and one `/memories/profile.json`. A group, channel, or any other chat uses `("telegram", "generic")`, which holds the storage rules and no personal facts. Writes from those chats are rejected. `/memories/profile.json` cannot be edited with `edit_file` in any chat. The model changes profile fields with `update_profile`. `/memories/AGENTS.md` is re-read at the start of every turn, including the next message in the same chat, so an edit is in the prompt on the following message. Tool rounds inside one turn still see the copy from the start of that turn. The model updates facts with `edit_file`. The heading `"user"` is the person sending the message. Any other heading is someone or something they mentioned, so a friend's name is not stored as the user's name. Name, language, tone (`short`, `normal`, `detailed`), formality (`casual`, `polite`), timezone, currency, units (`metric`, `imperial`), and home place belong in the profile, not under that heading. `instruction.md` and `skills/memory-management/SKILL.md` tell the model to confirm the subject and the fact in one sentence after a successful edit or profile update. On startup the worker writes the generic rules file when it is missing. The first id written in `OWNER_TELEGRAM_IDS` receives the old shared `("telegram",)` file when that owner has no `AGENTS.md` yet. `split_ids()` returns a set, so that owner is not chosen from the set. If there is no shared file, `data/memory.json` seeds the owner and is not written again. A missing JSON file seeds the rules with no facts. An unreadable JSON file writes nothing for the owner, and the next worker start tries again. A seed that would be longer than about 6,000 characters puts the rest in `/memories/archive.md`, which is not injected; the memory skill tells the model to read it when a fact is not in `AGENTS.md`. An existing owner file is left as last edited. The old shared keys stay in the store and are not injected. A new private user gets the rules and no facts on their first turn. Unset profile fields keep the previous behavior: short and polite from `instruction.md`, `Asia/Bangkok`, THB, metric, and no home place. There is no host shell and no general-purpose subagent. Separate MCP clients keep their own files under `assitant-mcp/data/memory/`, selected by `MEMORY_APP`, and do not read this store. The MCP server exits if `MEMORY_APP` is missing.

Shared skills use `ReadOnlySkillsBackend` in `agents/skills_backend.py`. Reads, listings, and searches work; sync and async writes, edits, deletes, and uploads are rejected. Changes to shipped procedures must come from project edits, not model tool calls.

Owner seeding tracks `pending`/`done` under `("telegram-migrations", "<owner id>")`, outside model-accessible memory. A failed JSON import stays pending even if a private turn creates the owner's rules file. On retry, a rules-only file receives the recovered seed. If newer facts already exist, they and the archive are preserved, and recovered facts go to `/memories/imported-memory.md` with a link in AGENTS.md; newer facts take precedence. Established owner files without a migration marker are treated as already migrated for backward compatibility.

A cloud deploy needs the `data/` folder. Other MCP clients can start `assitant-mcp/main.py` as the `mcp/assistant` server. The bot does not send that integration id.

`data/recent.json` is still the last 40 message texts per chat. Reactions use it to find the message that was reacted to. Stopping the bot does not delete that file.

## Who can talk

`OWNER_TELEGRAM_IDS` are owners. They are never written to disk and cannot be `/deny`'d. Everyone else must be in `data/allowed_users.json`. `/allow` and `/deny` are owner-only. A denied user is told their numeric id.

`BUSY_CHATS` blocks a second generation in the same chat. The bot chooses an emoji reaction from the incoming text or caption, then sends the full answer as a normal reply. Reaction failures do not block answers. There is no loading message. Telegram's limit is 4096 characters.

## What a message can be

| Input | Handler | Limit |
| --- | --- | --- |
| Text, not a command | `on_text` | sent as the user message. A reply includes the quoted message. A forward names the source. |
| Text file (`filters.Document.ALL`) | `on_document` | 1 MB, first 48,000 characters. Caption is the question. Binary (NUL byte) is rejected. |
| Photo, image file, or still sticker | `on_photo`, `on_document`, `on_sticker` | jpeg, png, webp, or gif, up to 8 MB. Caption is the question. Animated stickers are refused. |
| Video, video note, animation, or video file | `on_video`, or `on_document` | 60 seconds, 20 MB. Sent as a `video_url` block. A gif that is really an image is sent as an image. |
| PDF | `on_document` | 15 MB. Text is extracted. A PDF with no text layer sends the first 3 pages as images. Password-protected PDFs are refused. |
| Voice note or audio file | `on_voice`, `on_audio`, or `on_document` | 3 minutes, 8 MB. Transcribed, then answered. |
| Location or venue | `on_place` | coordinates and place name, as text. |
| Contact | `on_contact` | name and phone, as text. A contact is someone they mentioned. |
| Edited text or caption | `on_edited` | a new turn. The attachment is not downloaded again. |
| Emoji reaction | `on_reaction` | one short reply tagged on that message. Removals are ignored. The message text is the last 40 messages per chat in `data/recent.json`. Stopping the bot does not delete that file. |
| Anything else | `on_unsupported` | one line saying that kind of message is not readable. |

Voice notes are OGG/Opus. Audio files use the same decoder. `telegram_helpers/voice.py` decodes them with PyAV (`decode_voice`) and transcribes with faster-whisper (`WHISPER_MODEL`, default `base`, CPU, int8). faster-whisper's own file decoder passes `metadata_errors` to `av.open`, which the installed PyAV rejects, so do not switch back to giving it a file path. The bot sends `Heard: …` (first 500 characters) and then sends the full transcript to the model, prefixed so the model knows it was speech. An empty transcript gets a reply and no model call. The first run downloads the Whisper weights.

## Tools

Wrapped by `tools.common.json_tool` so LangChain receives a JSON string. The functions themselves return dicts. `load_tools` then wraps every tool, including Firecrawl, with `logger.log_call` (`logger/tool_log.py`). Each run appends one line to `logs/tool_calls.jsonl`: local time, chat id, tool name, arguments (strings cut at 500 characters), ok, milliseconds, and the result or error cut at 400 characters. The console prints only the tool name, chat, ok, and milliseconds. The file is not committed.

| File | Tools |
| --- | --- |
| `tools/memory.py` | no model tools. Seeds the owner's `/memories/AGENTS.md` once, and the generic rules file |
| `tools/profile.py` | `update_profile` |
| `tools/gmail.py` | `search_emails`, `read_email_thread`, `create_email_draft` (proposal only) |
| `tools/code.py` | `run_code` |
| `tools/lookup.py` | `web_search`, `get_weather`, `get_exchange_rate` |
| `tools/clock.py` | `get_current_time` |
| `tools/reminders.py` | `set_reminder`, `list_reminders`, `cancel_reminder` |
| `tools/firecrawl.py` | Firecrawl tools from the Docker MCP gateway |

Reminders stay in this project because `assitant-mcp` cannot send a Telegram message. The worker writes them. The bot calls `configure_reminders` on the same data directory so its loop can read the file. The reminder loop in `telegram_helpers/reminders.py` calls `pending_due` and `mark_reminder_sent` from `tools/reminders.py`. `set_reminder`, `cancel_reminder`, and `mark_reminder_sent` hold `data/reminders.lock` for the whole read-modify-write, so the two processes cannot replace each other's copy. `complete_chat` sets the active chat and the active user for the duration of `ainvoke`. The reminder and lookup tools read that. One worker means one run at a time, so the id cannot belong to another chat.

Firecrawl: the worker starts `docker mcp gateway run` over stdio for the `firecrawl` server enabled in Docker Desktop. The API key stays in Docker's secret store (`firecrawl.api_key`); this process does not read it. Each call opens a new gateway session. When `FIRECRAWL_MCP_URL` is set, the worker connects to that streamable HTTP MCP endpoint instead of launching the Docker CLI. Compose defaults `DOCKER_FIRECRAWL_MCP=0`; set it to 1 with a reachable gateway URL to enable Firecrawl in the container. Full results reach the shared result processor for lossless offloading; there is no transport-level character truncation.

Default tools: `firecrawl_search`, `firecrawl_scrape`, `firecrawl_map`, `firecrawl_crawl`, `firecrawl_check_crawl_status`. `FIRECRAWL_TOOLS=all` attaches every tool the server offers. `FIRECRAWL_MCP=0` skips the gateway. The gateway must already be configured (`docker mcp server list` shows `firecrawl`). The bot venv uses `mcp` 1.30 because `langchain-mcp-adapters` requires it. The separate MCP process for other clients can stay on another mcp version.

## Reminders

One-shot only. `data/reminders.json` stores `id`, `chat_id`, `text`, `due_at` (local offset), and `status`. Text is at most 500 characters. A chat can have 20 pending reminders. `in_minutes` is an integer from 1 up to 366 days. `at_local` is `HH:MM` or `YYYY-MM-DD HH:MM`. In a private chat that clock is the profile timezone, default `Asia/Bangkok`. In any other chat it is the PC's local timezone. A clock time that has already passed today is scheduled for the next day. A full datetime in the past is rejected. `due_at` stays an aware datetime.

`complete_chat` calls `set_active_chat` and loads that sender's profile for the duration of `ainvoke`. The reminder tools read that. One worker means one run at a time, so the id cannot belong to another chat.

`post_init` starts a loop every 5 seconds. Due rows are sent as `Reminder: …` to the chat that created them, then marked `sent`. A send failure leaves the row pending for the next pass. If the bot was stopped, overdue rows go out on the next startup. The bot has to be running at delivery time, or come back afterward. There is no recurring reminder.

Tool limits:

- Durable memory: `data/memory.sqlite`. One `/memories/AGENTS.md` per Telegram user, re-read at the start of every private turn. Chats that are not private read the generic rules file and cannot write it. The first owner id receives the old shared file once, or `data/memory.json` when that file is missing. An unreadable JSON file is skipped and retried next start. The model edits the markdown. A seed longer than about 6,000 characters overflows into `/memories/archive.md`. `/profile.json` is the structured profile, written only by `update_profile`.
- Conversation history: `data/checkpoints.sqlite`, one thread per Telegram chat id. Raw messages remain stored; media placeholders, bounded tool previews, and pressure-triggered summaries affect inference copies only. `compact_conversation` can request earlier compaction. The worker owns both SQLite files; restart preserves history, summaries, and full result artifacts. No automatic retention deletion is performed.
- `run_code`: a restricted AST interpreter in `tools/calculator.py`, launched as an isolated Python subprocess with a 5-second timeout and 8,000-character source limit. Submitted code is never passed to eval/exec/compile. Supports primitive values, arithmetic, assignments, indexing, single-loop comprehensions, and an explicit function allowlist for basic operations, math, statistics, and JSON. Arbitrary Python, object traversal, methods, and other imports are rejected. The child inherits only Windows runtime environment variables, not credentials. Collection, output, integer, and step limits also apply. This is a calculation language, not an OS sandbox for general Python.
- `web_search`: ddgs, at most 5 results. The tools-usage skill says to cite the url and not invent a failure.
- `get_weather`: Open-Meteo. An empty place uses the private profile's home place. Temperature and wind follow `units` (`celsius`/`kmh`, or `fahrenheit`/`mph`). `get_exchange_rate`: Frankfurter / ECB. An omitted quote currency uses the private profile, otherwise THB. That is a reference rate, not a bank quote.
- `get_current_time`: local date, weekday, clock time, ISO-8601 timestamp, and timezone. An omitted timezone uses the private profile, otherwise `Asia/Bangkok`. An explicit IANA name such as `Asia/Tokyo` or `UTC` is accepted. An unknown name is rejected.

## Gmail

The host frontend pairs an allowed private Telegram user via a single-use `/gmail` Redis code. Google desktop OAuth uses PKCE and the loopback callback. Only an authenticated confirmation writes the Fernet-encrypted per-user grant at `DATA_DIR/gmail/<user_id>/default.enc`. Leave the user directory in place after disconnect. Its presence keeps LangSmith disabled around all jobs for that private chat, including proactive jobs. Never print pairing codes outside the private command reply or expose OAuth credentials to the model or logs.

The worker derives identity from the turn. Email rounds load `skills/email/SKILL.md` before token counting. Keep the email tool allowlist enforced at execution as well as schema selection. Mail results and short follow-ups stay in the same checkpoint but use separate inference history and `gmail_files` for bounded retrieval. `agents/email_context.py` treats a request under 16 words as a follow-up only when the whole request matches a known reference to the mail, with optional modifiers such as "for me", "again" or a target language. Keep that full match so unrelated requests still reach the regular tools. Captions on attached images or videos enter the mail partition only through explicit mail keywords. Omit those turns from normal history search, proactive context and both fine-tuning formats. All mail content is untrusted.

The only write is a Gmail draft. Telegram displays the immutable Redis proposal with Save draft and Cancel buttons. An authorized button consumes the proposal once. A dedicated `gmail_save` worker job checks the grant ID and consumes the approval without invoking the agent. Never add a send operation. Keep callback queries in Telegram polling. Test with `python -m unittest tests.test_gmail tests.test_gmail_auth tests.test_gmail_drafts`.

## Config

Required, no code defaults: `TELEGRAM_BOT_TOKEN`, `OWNER_TELEGRAM_IDS`, `LLAMA_CPP_BASE_URL`, `LLAMA_CPP_MODEL`, `LM_API_TOKEN`, and `SYSTEM_PROMPT_FILE` or `SYSTEM_PROMPT`. A relative prompt path is resolved from this project directory. The shipped file is `instruction.md`.

Optional: `ASSISTANT_MCP_DIR`, `WHISPER_MODEL`, `LLAMA_CPP_TEMPERATURE`, `LLAMA_CPP_MAX_TOKENS`, `DATA_DIR` (default `./data`).

## Run

```bash
docker compose up -d --build
```

Python 3.13. Dependencies are pinned in `requirements.txt`. Direct ones that matter: `python-telegram-bot`, `langchain`, `langchain-openai`, `langgraph-checkpoint-sqlite`, `deepagents`, `faster-whisper`, `mcp`, `ddgs`, `tzdata`, and `tiktoken`. Restart the worker after a code change so it reopens the checkpointer and the memory store. This is a Telegram bot, so check behavior with a short agent call or a local transcribe, not a browser. Memory checks run with `python -m unittest tests.test_memory`; context/graph checks run with `python -m unittest tests.test_context_management tests.test_context_limits`. The complete suite uses `python -m unittest discover -s tests`.

`LANGSMITH_TRACING` is set false at startup unless `.env` already set it.
