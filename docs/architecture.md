# Chat with Agent: architecture and user flow

Based on the implementation inspected on 8 December 2026. See `README.md` for setup and usage, and `AGENTS.md` for implementation contracts.

The application is a private Telegram assistant. The Telegram process handles messages and presentation, Redis carries jobs and results, and a separate worker runs the agent against a local OpenAI-compatible model server.

## Architecture

```mermaid
flowchart TB
    U["User in Telegram"] <-->|Messages and replies| TG["Telegram Bot API"]
    subgraph Host["Local host"]
        subgraph Bot["Bot container - main.py"]
            H["Handlers and access checks"]
            P["Input preparation - telegram_helpers<br/>Text, media, PDFs, voice transcription"]
            UI["Spinner and result polling"]
            R["Reminder dispatch loop"]
            H --> P --> UI
        end
        Q[("Redis in Docker<br/>FIFO run queue and run status")]
        subgraph Worker["Worker container - workers/queue.py"]
            W["Claim queued run"]
            A["Deep Agents / LangGraph<br/>agents/agent.py"]
            C["ChatOpenAI adapter<br/>agents/model_client.py"]
            T["Tools<br/>Search, weather, exchange rates, time<br/>Code, reminders, profile"]
            F["Structured reply renderer<br/>agents/reply.py"]
            W --> A
            A <--> C
            A <--> T
            A --> F
        end
        L["LM Studio or llama.cpp<br/>Local model server"]
        CP[("checkpoints.sqlite<br/>History and scratch state per chat")]
        M[("memory.sqlite<br/>Durable facts and profile per user")]
        S["instruction.md and skills/"]
        RD[("reminders.json<br/>Shared file with locking")]
        AUX[("allowed_users.json and recent.json")]
        LOG[("tool_calls.jsonl")]
        GW["Docker MCP gateway<br/>Firecrawl"]
        UI -->|Submit run and poll status| Q
        Q -->|Dequeue and claim| W
        F -->|Store completed answer| Q
        C <-->|Chat Completions API| L
        A <--> CP
        A <--> M
        S --> A
        T --> RD
        RD --> R
        R -->|Mark sent| RD
        H <--> AUX
        UI --> AUX
        T --> LOG
        A <--> GW
    end
    TG --> H
    UI -->|Edit spinner into final answer| TG
    R -->|Send due reminder| TG
    T <-->|Lookups| WEB["External information services"]
    GW <--> FC["Firecrawl service"]
```

- Run `docker compose up -d --build` for Redis, the worker, and the bot, with the model server available separately. The worker validates the configured model at startup.
- The single worker processes one run at a time. `BUSY_CHATS` prevents a second generation in the same chat.
- Conversation history is keyed by Telegram chat ID. Private personal memory is keyed by sender user ID; non-private chats use generic memory and cannot write personal facts.
- The agent reloads durable facts at each turn and adds profile, timezone, today's date, and skill context. Exact clock time is a tool call, so the daily date line does not change the KV prefix on every turn. `ContextManager` then selects tools and prepares a bounded inference copy. Original messages and full tool results remain stored; completed history is summarized under pressure. A final serialized-request guard includes the `TelegramReply` schema. See [context management](context-management.md).
- Tools execute in the worker. The separate sibling `assitant-mcp` project is not part of this bot's execution path. The Firecrawl gateway is a separate integration.
- Replies are completed before display: despite its name, `stream_reply` displays a spinner and polls Redis rather than streaming model tokens.

## Sequential user flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Bot as Telegram bot
    participant Redis as Redis queue and run status
    participant Worker as Worker and agent
    participant State as Chat history and personal memory
    participant Model as Local model server
    participant Tools as Worker tools

    User->>Bot: Send text, attachment, voice, or reaction
    Bot->>Bot: Check access and validate input
    alt Not allowed or unsupported input
        Bot-->>User: Explain rejection
    else Accepted assistant request
        Bot->>Bot: Prepare text or media and transcribe speech if needed
        alt Chat already generating
            Bot-->>User: Ask user to try again shortly
        else Chat available
            Bot->>Bot: Mark chat busy
            Bot-->>User: Show loading message
            Bot->>Redis: Save queued run and append run ID
            Note over Bot,Redis: Run includes chat ID, user ID, private flag, and content
            Redis->>Worker: Pop next run ID
            Worker->>Redis: Atomically claim queued run as running
            Worker->>State: Load chat thread, user facts, and profile
            State-->>Worker: Conversation and personal context
            Worker->>Worker: Apply prompt, skills, and context management
            loop Model and tool rounds as needed
                Worker->>Model: Messages, context, and tool definitions
                Model-->>Worker: Tool call or final structured reply
                opt Tool requested
                    Worker->>Tools: Execute requested tool
                    Tools-->>Worker: Return result
                    Note over Worker,Tools: Memory and profile changes persist when requested
                end
            end
            Worker->>State: Persist conversation checkpoints
            Worker->>Worker: Render TelegramReply to plain text
            Worker->>Redis: Store done answer or error
            Note over Bot,Redis: Bot polls every 0.5 seconds while spinner runs
            Bot->>Redis: Read terminal run status
            Redis-->>Bot: Answer or error
            Bot-->>User: Replace loading message with result
            Bot->>Bot: Save recent text and clear chat busy flag
        end
    end
```

Normal bot commands such as `/help`, `/allow`, and `/deny` are handled by the Telegram process without an agent run. Voice input has an earlier busy guard while transcription runs; the diagram groups input preparation for readability.

The worker's generation timeout is 1,800 seconds; the bot waits an additional 60 seconds. If polling times out, the bot cancels the run and displays an error. An already executing model call can continue, but the worker checks cancellation before storing its result. Replies are truncated to Telegram's 4,096-character limit. If the model omits `TelegramReply`, the renderer falls back to its last assistant message.

## Reminder flow

```mermaid
sequenceDiagram
    actor User
    participant Agent as Worker agent
    participant File as reminders.json
    participant Bot as Telegram reminder loop
    User->>Agent: Ask for a reminder through the normal chat flow
    Agent->>File: set_reminder writes pending reminder with lock
    Agent-->>User: Confirm through the normal reply flow
    loop Periodic check
        Bot->>File: Read pending reminders that are due
        File-->>Bot: Due reminders
    end
    Bot-->>User: Send reminder through Telegram
    Bot->>File: Mark sent after successful delivery, with lock
```

Source entry points: [Telegram handlers](../telegram_handlers/__init__.py), [run queue and status](../jobs/store.py), [worker lifecycle](../workers/queue.py), [agent and memory routing](../agents/agent.py), [model adapter](../agents/model_client.py), [reply schema and renderer](../agents/reply.py), and [tool registration](../tools/__init__.py).
