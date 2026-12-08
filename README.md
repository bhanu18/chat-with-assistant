# Personal Assistant

A private Personal assistant powered by a local model in an OpenAI-compatible server. It remembers conversations, stores facts and preferences per user, searches the web, performs calculations, and sends one-shot reminders.

```text
Telegram -> main.py -> Redis -> workers.queue -> local model + tools
```

The Telegram process handles messages and reminder delivery. A separate worker runs the Deep Agents agent and its tools on the host. Redis carries requests and answers. Replies show a loading indicator followed by the full answer; tokens are not streamed.

## Requirements

- Python 3.13.
- Docker with Docker Compose for Redis.
- A Telegram bot token and your numeric Telegram user ID.
- A running OpenAI-compatible server with a loaded model that supports tool calls. Image and video inputs require corresponding model/server support.
- Optional: Docker Desktop's MCP gateway with Firecrawl enabled for page reading and crawling.

## Setup

Run from the project directory in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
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

For an initial setup without Firecrawl, add this to `.env`:

```env
FIRECRAWL_MCP=0
```

To enable Firecrawl, configure its server and API key in Docker Desktop's MCP tooling, check that `docker mcp server list` includes `firecrawl`, and set `FIRECRAWL_MCP=1`. The API key stays in Docker's secret store. Firecrawl is enabled by default; the worker exits if its configured gateway is unavailable.

## Run

Start Redis:

```powershell
docker compose up -d
```

Start one worker in a terminal with the virtual environment activated:

```powershell
python -m workers.queue
```

Start the Telegram process in a second terminal, also with the virtual environment activated:

```powershell
python main.py
```

Keep both terminals in the project directory so they use the same `.env` and data directory. Keep the model server running. Send `/start` to the bot, then a short message to check the full path. Restart the worker after changing agent code, configuration, or shipped skills.

To stop, press Ctrl+C in each Python terminal and run `docker compose stop`. Restarting preserves conversation history and memory. Reminders require the Telegram process to be running; overdue reminders are delivered after it starts again.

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

- Each Telegram chat has its own persistent conversation thread. Older conversations are summarized, and old media is replaced with placeholders to limit context size.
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
| `LLAMA_CPP_TEMPERATURE` | `0.7` | Model sampling temperature |
| `LLAMA_CPP_MAX_TOKENS` | `2048` | Output token allowance |
| `LLAMA_CPP_CONTEXT_TOKENS` | `32768` | Local context budget; must match the server's loaded window |
| `FIRECRAWL_MCP` | `1` | Enable the Docker MCP Firecrawl integration |
| `FIRECRAWL_TOOLS` | Search, scrape, map, crawl, crawl status | Comma-separated tool names, or `all` |

Context length is configured when loading the model in the server; the bot's context budget does not change that setting. LangSmith tracing is disabled at startup unless explicitly configured in the environment.

## Development

```powershell
python -m unittest discover -s tests
```

Focused memory checks run with `python -m unittest tests.test_memory`. They cover memory reload, user isolation, profiles, tool defaults, and summary retention.

See [AGENTS.md](AGENTS.md) for implementation contracts and [docs/architecture.md](docs/architecture.md) for architecture and message-flow diagrams.
