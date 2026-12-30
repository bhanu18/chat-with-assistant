# Personal Assistant

A private Personal assistant powered by a local model in an OpenAI-compatible server. It remembers conversations, stores facts and preferences per user, searches the web, performs calculations, and sends one-shot reminders.

```text
Telegram -> main.py -> Redis -> workers.queue -> local model + tools
```

The Telegram process handles messages and reminder delivery. A separate worker container runs the Deep Agents agent and its tools. Redis carries requests and answers. Replies show a loading indicator followed by the full answer; tokens are not streamed.

## Requirements

- Python 3.13 for optional host development; the Docker image includes Python.
- Docker with Docker Compose for the bot, worker, and Redis.
- A Telegram bot token and your numeric Telegram user ID.
- A running OpenAI-compatible server with a loaded model that supports tool calls. Image and video inputs require corresponding model/server support.
- Optional: Docker Desktop's MCP gateway with Firecrawl enabled for page reading and crawling.

## Setup

Run from the project directory in PowerShell:

```powershell
Copy-Item .env.example .env
```

Fill in `.env` with your own values. Keep it local; `.env.example` is the shareable template.

| Required variable | Value |
| --- | --- |
| `TELEGRAM_BOT_TOKEN` | Your Telegram bot token |
| `OWNER_TELEGRAM_IDS` | Comma-separated numeric Telegram user IDs |
| `LLAMA_CPP_BASE_URL` | Model server URL, such as `http://127.0.0.1:1234` |
| `LLAMA_CPP_MODEL` | Loaded model ID or alias |
| `LM_API_TOKEN` | Model server API token, sent as a Bearer token |
| `SYSTEM_PROMPT_FILE` | `instruction.md`, included in this repository |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` for the included Redis service |

The `LLAMA_CPP_*` variables configure the model server connection. The client adds `/v1` to the server URL when needed and uses `/v1/chat/completions`. The worker checks available models at startup. `SYSTEM_PROMPT` can supply an inline prompt when `SYSTEM_PROMPT_FILE` is unset.

Firecrawl is optional and disabled by default in Compose. See the Docker gateway setup below to enable it.

## Run with Docker

Set `DOCKER_MODEL_BASE_URL` in `.env` to the model server address reachable from Docker, for example `http://host.docker.internal:1234`. Use the actual server port. The server must listen on an interface reachable from containers; `127.0.0.1` inside a container refers to that container.

Stop any host instances of `python main.py` and `python -m workers.queue` before starting the containers. Run exactly one bot and one worker against the shared data.

```powershell
docker compose up -d --build
docker compose ps
docker compose logs -f bot worker
```

Compose starts Redis first and waits for its health check. The bot and worker share the host `data/` directory (or `DATA_DIR`) and top-level `logs/`. Whisper downloads are cached under the data directory. Secrets come from `.env` at runtime and are excluded from the image. The model server runs separately on the host.

Send `/start` to the bot, then a short message. After code or skill changes, rerun `docker compose up -d --build`. Stop all services with `docker compose stop`. Data remains on disk; overdue reminders are sent when the bot starts again.

### Firecrawl in Docker

The container does not run the host's `docker mcp` command. Set `DOCKER_FIRECRAWL_MCP=1` and `FIRECRAWL_MCP_URL` to an accessible streamable HTTP MCP gateway endpoint to enable Firecrawl. The Compose default is off. The host-only setup can still use the stdio gateway with `FIRECRAWL_MCP=1` and no URL.

### Optional host development

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
docker compose up -d redis
```

With container bot and worker stopped, run `python -m workers.queue` and `python main.py` in separate activated terminals. Host processes use `LLAMA_CPP_BASE_URL` and `REDIS_URL` from `.env`.

## Messages and commands

Send text, reply to a message, or attach a caption as your question. The bot also handles forwarded messages, edited text/captions, emoji reactions, locations, and contacts.

| Attachment | Limit and handling |
| --- | --- |
| Text file | 1 MB; first 48,000 characters |
| Photo, image, or still sticker | 8 MB; animated stickers are refused |
| Video, video note, or animation | 20 MB and 60 seconds |
| PDF | 15 MB; extracts text or sends the first 3 pages as images when there is no text layer; password-protected PDFs are refused |
| Voice note or audio | 8 MB and 3 minutes; transcribed locally with faster-whisper |

The first transcription downloads the Whisper model. Only one generation runs per chat at a time. Telegram replies are limited to 4,096 characters.

| Command | Access | Purpose |
| --- | --- | --- |
| `/start` | Everyone | Introduction or access instructions |
| `/help` | Allowed users | Usage help |
| `/users` | Allowed users | List owners and allowed IDs |
| `/allow <id>` | Owners | Grant access |
| `/deny <id>` | Owners | Revoke access for a non-owner |

Owners come from `.env` and cannot be denied with `/deny`. Other users must be added to the allowlist. A denied user is shown their numeric ID so they can request access.

## Memory and tools

- Each Telegram chat has its own persistent conversation thread. Inference uses a bounded view: older conversations are summarized and old media is replaced with placeholders without rewriting the original messages.
- Private chats share durable facts and a structured profile per Telegram user. Other chats use generic memory rules and cannot write personal memory.
- Profiles support name, language, tone, formality, timezone, currency, units, and home place. Defaults include `Asia/Bangkok`, THB, and metric units.
- Tools include web search, weather, reference exchange rates, the current date and time, optional Firecrawl tools, and restricted calculations. `run_code` uses a limited calculation interpreter; it does not execute arbitrary Python or shell commands. The system prompt includes today's local date and weekday; `get_current_time` returns the exact clock time.
- Reminders are one-shot, with up to 20 pending per chat. Ask for a delay or a local date/time; private chats use the profile timezone. Recurring reminders are not supported.

The core prompt is in `instruction.md`. Detailed model procedures live in `skills/` and are read when relevant. The separate `assitant-mcp` project is not required by this bot.

## Local data and privacy

Runtime files live under `data/` by default:

| File | Contents |
| --- | --- |
| `checkpoints.sqlite` | Conversation history and thread scratch state |
| `memory.sqlite` | Durable facts and profiles per user |
| `recent.json` | Recent message texts used for reactions |
| `fine-tuning/<account-key>.jsonl` | Selected training pairs for one private chat, created only on explicit export |
| `fine-tuning/trajectories/` | Tool-calling trajectory JSONL for local LoRA training, created only on explicit trajectory export |
| `reminders.json` | Pending and completed reminders |
| `allowed_users.json` | Access list for non-owners |


Tool arguments and shortened results/errors are written to `logs/tool_calls.jsonl` in the project root, independently of `DATA_DIR`. The `logs/` folder is ignored by Git.

Back up the data directory when moving the bot. Redis also stores queued message content and results temporarily in its Docker volume. Telegram and enabled external lookup services receive the content needed for their operations; local model inference does not make every operation offline.

`.gitignore` excludes `.env`, environment variants, `data/`, local editor settings, database files, logs, and common private-key files. Keep credentials and personal data out of source files and examples. If you change `DATA_DIR`, ensure that location is also excluded from Git. Git ignores do not remove files or author information already present in commit history.

## Frontend accounts

Run `python -m frontend.server` on the host. The browser opens a local sign-in page. Send `/gmail` to the bot in a private Telegram chat and enter the single-use code within five minutes. Sign-in requires the bot and the same Redis database. Gmail configuration is only needed to connect a mailbox.

- **Users** on the bot's allowlist see **My connections** for their own Telegram ID. Removing a user blocks their next authenticated request.
- **Admins** listed in `OWNER_TELEGRAM_IDS` also see **All connections**. The overview shows masked Gmail addresses, permissions and connection status, including saved grants for removed users. Only the linked user can change a grant.
- Sessions last 30 minutes. Use **Sign out** before handing over the browser. The frontend stays on the host computer. Anyone with access to the host files and shell can run the local admin tool.

Use `python -m frontend.server --admin` on the host for a local, read-only overview of **All connections**. This session has no Telegram identity and cannot change Gmail grants. The server listens on `127.0.0.1` on a temporary port. Keep the admin tab private.

### Frontend architecture

`frontend/server.py` launches FastAPI with Uvicorn, serves the three public assets and checks the host, origin and session for API requests. The frontend does not read chat checkpoints or training exports.

New API routes default to admin-only. `POST /api/login` exchanges a private Telegram code for an in-memory session. `POST /api/session` identifies the signed-in account and `POST /api/logout` revokes the session and its pending grant. `POST /api/connections` lists connection metadata for admins. `POST /api/gmail` derives the linked user from the session. The OAuth redirect to `GET /api/gmail/callback` requires the expected loopback host and one-time state.

## Connect Gmail

Gmail is optional. Each allowed Telegram user can connect one active account from a trusted computer running the local frontend. Both the host and worker need the same data directory, encryption key and Google client. The frontend also needs the bot's Redis database, normally `redis://127.0.0.1:6379/0` on the host.

1. In [Google Cloud](https://console.cloud.google.com/), enable the Gmail API for your project. Configure Google Auth Platform, select the External audience and add your Google account as a test user. Create a [Desktop app OAuth client](https://developers.google.com/identity/protocols/oauth2/native-app). Add the client ID and secret to the project `.env` as `GMAIL_CLIENT_ID` and `GMAIL_CLIENT_SECRET`.
2. In the host Python environment, run the following from the repository root. The key initializer sets `GMAIL_TOKEN_ENCRYPTION_KEY` in `.env` without displaying or replacing an existing key. Back it up securely.

```powershell
python -m pip install -r requirements.txt
python -m scripts.gmail_key
docker compose up -d --build
python -m frontend.server
```

3. Sign in with your private `/gmail` code, open **My connections** and choose **Connect Gmail**. Keep the frontend running until you return from Google. Check the Telegram ID and Google address before confirming. Sign out when done.
4. Try “Show my unread emails” and “Summarize the first one.” Search returns 10 messages by default and at most 20. Thread reads include the latest 20 messages with up to 6,000 characters each. Long results use bounded previews. Attachments are skipped.
5. For drafts, choose **Enable drafts** in **My connections**. Select the same Google account. Ask “Draft a reply to the last email saying I can attend.” Check every part of the Telegram preview. **Save draft** creates one Gmail draft, **Cancel** discards it, and unused proposals expire after ten minutes. Send manually in Gmail. If a save times out, check Drafts before retrying.

### Permissions, retention and troubleshooting

- The first grant requests `gmail.readonly`. Drafts add `gmail.compose`, which [also permits sending](https://developers.google.com/workspace/gmail/api/auth/scopes). The worker's only mail write is draft creation. The approval button is bound to the private Telegram user and the current connection.
- Use **My connections** to reconnect, switch accounts or disconnect. Disconnect removes the local credential. Revoke the grant in [Google Account connections](https://myaccount.google.com/connections) if desired. Google [expires external Testing grants after seven days](https://developers.google.com/identity/protocols/oauth2#expiration) for these scopes. For longer use, review Google's restricted scope requirements, move the OAuth audience to Production when appropriate, and reauthorize.
- Keep the host and browser profile private. Anyone with access to the host data files can read local conversations. Credential files under `DATA_DIR/gmail` are encrypted. Local checkpoints, Redis jobs, recent replies and Telegram may contain email text. Disconnecting leaves chat history intact. Keep the per-user Gmail directory in place to retain tracing protection. LangSmith stays disabled for linked private chats, including after disconnect. Email turns are excluded from training review and proactive context. The configured model still processes email, so use a trusted endpoint.
- If pairing fails, check the host Redis URL, test-user list, OAuth client type and shared key. Request a fresh code after expiry. Recreate the worker and restart the frontend after changing `.env`. Restore the original encryption key if files cannot be decrypted.

## Review and export fine-tuning examples from the terminal

Run `python -m scripts.finetune` from the project root for help. The CLI reads the trusted `checkpoints.sqlite` in `DATA_DIR` (default `./data`). It works offline without the frontend, Telegram or Redis. It does not start training or upload examples.

```powershell
python -m scripts.finetune --list
$account = 'replace-with-account-key'
python -m scripts.finetune --account $account --limit 40
python -m scripts.finetune --account $account --limit 40 --export example-key-1 example-key-2
```

Copy the account key from the masked list. The preview prints eligible pairs newest first. Check each pair for permission, privacy and accuracy, then replace the example keys with the ones you approved. Keep the same limit for preview and export. Only `--export` writes to the account's JSONL file. Avoid previewing private chats in a shared terminal.

`--format pairs` is the default. It saves selected user and assistant message pairs under `DATA_DIR/fine-tuning/<account-key>.jsonl`.

### Trajectory export for local tool-calling fine-tuning

Use `--format trajectory` to export complete turns: the user message, intermediate tool calls and results, and the raw final `TelegramReply` call (or a plain assistant reply). Each JSONL record includes `instruction.md` as the system message and the tool schemas used or selected for that turn. Tool results other than `TelegramReply` are trimmed to `--max-tool-chars` (default 800). `--limit 0` considers every eligible turn.

Preview prints keys and counts only. Export writes under `DATA_DIR/fine-tuning/trajectories/` and never updates `fine-tuning/<account-key>.jsonl`. The default `--eval-split 0.2` writes `<account>.train.jsonl` and `<account>.eval.jsonl`; `--eval-split 0` writes a single `<account>.jsonl`. `--seed` keeps the split deterministic.

```powershell
python -m scripts.finetune --account $account --format trajectory --limit 0
python -m scripts.finetune --account $account --format trajectory --limit 0 --export example-key-1
python -m scripts.finetune --account $account --format trajectory --limit 0 --eval-split 0.2 --seed 7 --export-all
python -m scripts.finetune --account $account --format trajectory --limit 0 --eval-split 0 --max-tool-chars 800 --export-all
```

Keep trajectory files private. Ordinary `https://` links are allowed in tool messages and search or scrape arguments so lookup turns are not discarded, while credentials, contact details, local paths and reasoning tags are still rejected. Examples over 2,048 estimated tokens are skipped. Review every record before training.

### Inspect the saved file

Open `DATA_DIR/fine-tuning/<account-key>.jsonl` in a local text editor to inspect the exported pairs.

Each UTF-8 line contains one standalone user/assistant pair. Embedded line breaks are escaped.

```json
{"messages":[{"role":"user","content":"What is a haiku?"},{"role":"assistant","content":"A short form of Japanese poetry."}]}
```

### Source and privacy limits

The exporter opens SQLite read-only and reconstructs the latest root checkpoint from snapshots and committed message writes. The reaction cache in `recent.json` omits roles, collapses whitespace and truncates messages. The exporter uses positive numeric Telegram chat threads only, skips groups, and pairs each plain user input with its own final text or successfully acknowledged `TelegramReply`. Structured replies use the bot's renderer. Checkpoints record generated replies before Telegram delivery and its length limit, so they cannot prove what the recipient saw.

The exporter omits system messages, tool output, reasoning metadata, summaries, attachments, forwarded or quoted prompts, reactions, incomplete turns and message identifiers. It rejects entire pairs containing configured secrets or common patterns for credentials, contact details, IDs, links and other private information. Filters can miss names, addresses and indirect identifiers, and may exclude useful text such as long numbers. **Review every pair manually.** The account key in the filename is a stable pseudonym, not a guarantee of anonymity. Keep exports and backups private and outside version control.

## Optional configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `./data` | Runtime storage directory |
| `WHISPER_MODEL` | `base` | Local speech transcription model |
| `LLAMA_CPP_TEMPERATURE` | Task-dependent | Optional legacy sampling override for all tasks |
| `LLAMA_CPP_MAX_TOKENS` | Task-dependent: 4096 or 8192 | Optional legacy output override for all tasks |
| `LLAMA_CPP_CONTEXT_TOKENS` | `32768` | Local context budget; must match the server's loaded window |
| `FIRECRAWL_MCP` | `1` | Enable the Docker MCP Firecrawl integration |
| `FIRECRAWL_TOOLS` | Search, scrape, map, crawl, crawl status | Comma-separated tool names, or `all` |

Context length is configured when loading the model in the server; the bot's context budget does not change that setting. LangSmith tracing is disabled at startup unless explicitly configured in the environment.

Context control runs on every model round, including tool follow-ups and summary calls. The default prompt allowance is 23,552 tokens (32,768 context minus 8,192 completion reserve and 1,024 safety margin). At 80% pressure the worker summarizes completed history automatically. Tool schemas are selected by intent; `discover_tools` makes additional configured tools available. Full large results remain in thread-local artifacts with bounded retrieval.

See [context management](docs/context-management.md) for configuration, migration notes, measurements, and limitations. `.env.example` lists overrides; your existing `.env` is not rewritten.

## Development

```powershell
python -m unittest discover -s tests
python -m scripts.benchmark_context --fixture data/postman/ferryman.request.json
python -m scripts.benchmark_context --fixture data/postman/ferryman.request.json --server
```

Focused memory checks run with `python -m unittest tests.test_memory`. They cover memory reload, user isolation, profiles, tool defaults, and summary retention.

The benchmark never executes captured tools or writes to the conversation databases. `--server` uses the configured model server's template/tokenizer endpoints. Without it, counts are conservative estimates. Add `--summarize` only to also run isolated summary inference. Private captured requests remain under ignored `data/`.

See [AGENTS.md](AGENTS.md) for implementation contracts and [docs/architecture.md](docs/architecture.md) for architecture and message-flow diagrams.

## Proactive Telegram suggestions

Off by default. Set `PROACTIVE_ENABLED=true` in `.env` and recreate both bot and worker.
Keep `PROACTIVE_OWNER_ONLY=true` for private owner chats. Setting it to false includes
allowlisted private users. Group activity never enables a suggestion. A user needs
a private update while enabled and a text conversation in their checkpoint.

The bot checks every 30 minutes by default. After two hours of inactivity each
check has a 15% chance of queuing an evaluation when the worker is idle.
The worker enforces 09:00–22:00 in the profile timezone (default Asia/Bangkok).
Equal start and end times allow all day. Overnight ranges work too. The default
limit is two deliveries per local day, six hours apart, doubled to twelve hours
when there has been no private interaction since the last suggestion.

The worker uses one tool-free model call with up to 512 completion tokens and a
90-second deadline. A queued chat interrupts evaluation. The model sees bounded
text from the same thread, private facts, profile and previous topics. It can
decline. Invalid decisions and exact case-insensitive repeats of the last ten
topics or messages are skipped. The bot checks activity and access again before
sending. Only confirmed deliveries are queued for insertion into chat history.
Internal prompts never enter chat history. Redis stores per-user activity,
delivery counters and the last ten suggestions under `proactive:user:<id>`.
Telegram delivery and Redis persistence are separate operations. An interruption
between them can leave a delivered suggestion missing from history or counters.

### Quick local check

Run from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_proactive -v
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

For a temporary owner-only smoke test, set these values in `.env` with your
model server running. This can send a real Telegram message.

```dotenv
PROACTIVE_ENABLED=true
PROACTIVE_OWNER_ONLY=true
PROACTIVE_CHECK_INTERVAL_MINUTES=1
PROACTIVE_TRIGGER_PROBABILITY=1
PROACTIVE_MIN_INACTIVITY_MINUTES=1
PROACTIVE_ACTIVE_START=00:00
PROACTIVE_ACTIVE_END=00:00
PROACTIVE_MAX_MESSAGES_PER_DAY=1
```

```powershell
docker compose up -d --build
docker compose logs -f bot worker | Select-String 'Proactive|Background job'
```

1. Send a private message about an unfinished task, such as "I still need to compare two indexes for my slow query tomorrow." Wait for the normal reply and leave the chat idle for two scheduler ticks.
2. Look for `Proactive evaluation started`. Probability 1 guarantees the random gate passes. Silence remains a valid model decision. A busy worker, cooldown or daily cap can also skip inference.
3. If a suggestion arrives, reply "Can you explain that idea?" and check that the answer uses the delivered suggestion. Confirm no second suggestion arrives that local day.
4. During another eligible evaluation, send an ordinary message. Check that it gets a normal answer without a stale suggestion. Group and non-owner chats should receive no proactive messages.
5. Restore the defaults from `.env.example` or set `PROACTIVE_ENABLED=false`. Run `docker compose up -d` to apply the change. Redis counters survive a container restart.
