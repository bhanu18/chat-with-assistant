# Telegram → llama.cpp bot

Private Telegram bot that runs on your PC and streams replies from a local [llama.cpp](https://github.com/ggerganov/llama.cpp) server (Qwen MoE or any GGUF model).

- **Stateless**: each Telegram message is a fresh prompt (no chat memory).
- **Streaming**: the bot edits one reply message as tokens arrive.
- **Allowlist**: only you (owners) and users you `/allow` can chat.

## Prerequisites

1. A Telegram bot token from [@BotFather](https://t.me/BotFather).
2. Your Telegram numeric user id (e.g. from [@userinfobot](https://t.me/userinfobot)).
3. llama.cpp server running with the OpenAI-compatible HTTP API, for example:

```bash
./llama-server -m /path/to/qwen-moe.gguf --port 8080
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```env
TELEGRAM_BOT_TOKEN=123456:ABC...
OWNER_TELEGRAM_IDS=123456789
LLAMA_CPP_BASE_URL=http://127.0.0.1:8080
# Optional if your server expects a model name:
# LLAMA_CPP_MODEL=qwen
```

## Run

Start llama.cpp first, then:

```bash
source .venv/bin/activate
python -m bot.main
```

Open a chat with your bot and send `/start`, then any text.

## Commands

| Command | Who | What |
|---|---|---|
| `/start` | allowed | Intro |
| `/help` | allowed | Usage |
| `/users` | allowed | List owners + allowed ids |
| `/allow <id>` | owner | Add a Telegram user id |
| `/deny <id>` | owner | Remove a Telegram user id |

Users you have not allowed get a short rejection that includes their Telegram id so you can `/allow` them.

## Notes

- Keep llama.cpp and this bot on the same machine (default `http://127.0.0.1:8080`).
- Allowlist is stored in `data/allowed_users.json` (gitignored).
- Owners always come from `OWNER_TELEGRAM_IDS` and cannot be `/deny`'d.
- Telegram edits are rate-limited; the bot batches stream chunks (~0.45s) into one growing message.
