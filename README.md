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
- Tools include web search, weather, reference exchange rates, optional Firecrawl tools, and restricted calculations. `run_code` uses a limited calculation interpreter; it does not execute arbitrary Python or shell commands.
- Reminders are one-shot, with up to 20 pending per chat. Ask for a delay or a local date/time; private chats use the profile timezone. Recurring reminders are not supported.

The core prompt is in `instruction.md`. Detailed model procedures live in `skills/` and are read when relevant. The separate `assitant-mcp` project is not required by this bot.

## Local data and privacy

Runtime files live under `data/` by default:

| File | Contents |
| --- | --- |
| `checkpoints.sqlite` | Conversation history and thread scratch state |
| `memory.sqlite` | Durable facts and profiles per user |
| `recent.json` | Recent message texts used for reactions |
| `reminders.json` | Pending and completed reminders |
| `allowed_users.json` | Access list for non-owners |


Tool arguments and shortened results/errors are written to `logs/tool_calls.jsonl` in the project root, independently of `DATA_DIR`. The `logs/` folder is ignored by Git.

Back up the data directory when moving the bot. Redis also stores queued message content and results temporarily in its Docker volume. Telegram and enabled external lookup services receive the content needed for their operations; local model inference does not make every operation offline.

`.gitignore` excludes `.env`, environment variants, `data/`, local editor settings, database files, logs, and common private-key files. Keep credentials and personal data out of source files and examples. If you change `DATA_DIR`, ensure that location is also excluded from Git. Git ignores do not remove files or author information already present in commit history.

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
