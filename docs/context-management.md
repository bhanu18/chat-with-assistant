# Context management

The worker keeps full conversation messages in the existing SQLite checkpointer and prepares a separate inference view. No new database or vector service is used. Durable facts and profiles retain their existing per-user namespaces.

## Architecture

```mermaid
flowchart TD
    A[New Telegram message and saved thread] --> B[Profile, skills, memory prompt]
    B --> C[ContextManager]
    C --> D[ToolSelector]
    C --> E[HistoryCompactor]
    C --> F[ToolResultProcessor]
    D --> G[Count serialized request including TelegramReply]
    E --> G
    F --> G
    G --> H{Within budget?}
    H -->|yes| I[Model inference]
    H -->|no| J[Bounded reduction or useful error]
    I --> K[Tools and raw result persistence]
    K --> C
    I --> L[TelegramReply renderer]
```

`ContextMiddleware` occupies the former summarization slot. Its before-model hook adds full result artifacts without replacing messages. `_FreshMemoryMiddleware` calls the coordinator after prompt injection, so it sees the actual profile, skills, and memory prompt. The model client's HTTP request hook validates the final serialized body, including the structured reply schema. Summary inference uses the same guarded client.

### Components and interfaces

- `ContextManager.build_context(request)` returns a prepared `ModelRequest`, checkpoint updates, and payload-free diagnostics. `invoke` permits one strictly smaller model-call retry on context overflow; it never restarts the graph or replays tools.
- `ToolSelector.select_tools(...)` routes obvious intents, short follow-ups, and active tool categories. Registered tools remain executable under their existing permission checks. The `discover_tools(query)` tool persists additional selections only for the current turn. `TelegramReply` stays under LangChain's existing required `ToolStrategy`; simple answers need one call.
- `HistoryCompactor` preserves the current human message and active sequence, strips completed-turn reasoning only from request copies, and stores incremental summaries using the existing `_summarization_event` format. Bounded chunks produce structured summaries. A failed summary becomes explicitly partial source excerpts, including available prior-summary context. `search_conversation_history(query, limit=5, max_tokens=2000)` searches the runtime's thread without accepting a chat ID.
- `ToolResultProcessor` saves raw results in the existing thread-local `/large_tool_results/` area and returns bounded previews with references. Calculation and file excerpts can use the 3,000-token single-result allowance; other results default to 1,500. The aggregate active-result allowance is 8,000. Exact duplicate outputs keep separate response IDs. `retrieve_tool_result(artifact_id, query, offset, limit, character_offset)` returns exact excerpts; continuation offsets recover long single lines without skipping their tails.
- `TokenCounter` applies the serving chat template and tokenizes its rendered text. Exact text counts are labelled `server_template`. Unsupported endpoints temporarily fall back to a conservative byte floor plus a local BPE estimate, labelled `estimated`. BPE initialization uses only a checksum-validated local tiktoken cache; a missing or unusable cache selects byte estimates until worker restart, without downloading data during a request. Vision/video use conservative allowances and remain estimates. The server must load the context window configured in the worker.

Filesystem archive reads are clamped to 100 lines. Tool output processing still bounds very long lines. Retrieval never follows archive links automatically. Full original results and files remain stored; model-facing truncation is explicitly marked.

### Inline verification

`ToolSelector.needs_verification` checks the latest user text independently of tool permissions and completion profiles. The worker reads `skills/reasoning-verification/SKILL.md` once at startup. Matching requests include its body before prompt counting and history reduction. Other requests receive neither the body nor a catalog entry. Finalization keeps its existing verified-findings instructions and reduced limits. No separate verification step runs in the graph.

Run `python -m scripts.benchmark_reasoning` from the project root with the worker environment and model server available. It uses the fixed ferryman question, seed 42, temporary calculator storage and in-memory chat state. The first prompt is counted with and without the skill using the same tokenizer. Only the complete prompt is sent for generation. Compare tool calls, completion tokens, elapsed time and the returned answer across versions. The correct minimum is 14 coins in both cases.

A local comparison on 2026-12-12 used one run per version. The same prompt without the inline skill measured 3,658 tokens. Both versions reserved 8,192 completion tokens per normal reasoning call.

| Version | First prompt | Skill tokens | Inferences | Generated tokens | Elapsed | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Previous inline skill | 3,820 | 162 | 4 | 4,393 | 374.37 s | Fallback |
| Revised inline skill | 3,744 | 86 | 4 | 4,464 | 301.90 s | Correct costs and route, incomplete proof |

Both runs exhausted three calculator attempts. The revised answer came during finalization. It claimed exhaustive checking without showing it and described the bank occupants incorrectly. Independent shortest-path enumeration over bank assignments and boat side gives 14 in each variant. Cache reuse differed, so the timings do not establish a repeatable speedup.

## Configuration

All options are environment variables; no new YAML loader is needed. Values are validated at startup. `LLAMA_CPP_CONTEXT_TOKENS` remains the context-window setting (32,768 by default).

| Variable suffix after `CONTEXT_` | Default |
| --- | ---: |
| `RESERVED_COMPLETION_TOKENS` | 8192 |
| `SAFETY_MARGIN_TOKENS` | 1024 |
| `SYSTEM_BUDGET` / `TOOLS_BUDGET` | 2000 / 2000 |
| `MEMORY_BUDGET` / `SUMMARY_BUDGET` / `RECENT_BUDGET` | 1000 / 2000 / 3000 |
| `RESULT_BUDGET` / `SINGLE_RESULT_BUDGET` / `ACTIVE_RESULTS_BUDGET` | 1500 / 3000 / 8000 |
| `REDUCE_PRESSURE` / `COMPACT_PRESSURE` / `AGGRESSIVE_PRESSURE` | 0.70 / 0.80 / 0.90 |
| `TOKENIZER_MODE` | `auto` (`estimate` disables server counting) |
| `TOKENIZER_TIMEOUT` | 3 seconds per request |
| `OFFLOAD_RESULTS` / `DEDUPLICATE_RESULTS` | true / true |

The prompt budget is `context - max(reserved_completion, task_completion) - safety`, or 23,552 tokens with defaults. Component budgets are soft targets; essential system instructions are never clipped to meet their target. Relevant schemas may borrow spare prompt capacity. If required content cannot fit, inference is rejected instead of silently dropping the current request. With result offloading disabled, oversized raw results can therefore cause rejection.

| Task | Completion tokens | Temperature |
| --- | ---: | ---: |
| general | 4096 | 0.7 |
| tool_selection | 2048 | 0.1 |
| reasoning | 8192 | 0.2 |
| coding | 8192 | 0.2 |
| research | 4096 | 0.3 |
| summarization | 4096 | 0.2 |

Set `GENERATION_<TASK>_MAX_TOKENS` and `GENERATION_<TASK>_TEMPERATURE` to override a task. Precedence is task override, legacy `LLAMA_CPP_MAX_TOKENS` / `LLAMA_CPP_TEMPERATURE`, then task default. Tool selection is deterministic and does not introduce model calls. Completion budgets include reasoning. Only calculator finalization supports an optional provider-specific reasoning cap.

## Calculator retries and finalization

Each turn starts with a fresh `run_code` policy. The worker serializes batched attempts and stops at the first of three consecutive failures, five total failures or two duplicate rejections. A success resets only the consecutive count. Distinct invalid inputs count as failures. A normalized fingerprint lets the worker reuse a deterministic rejection with the new tool-call ID. Duplicates count separately. Timeouts and infrastructure failures are never cached.

After calculator use, the worker reserves the last 180 seconds of the 1,800-second deadline for finalization. At 1,620 seconds it stops dispatching calculations and interrupts normal inference. Reaching a retry limit can trigger finalization earlier. The worker allows one `TelegramReply` call for verified findings and unresolved conclusions, with at most 180 seconds and a three-second margin before the global deadline. If fewer than eight usable seconds remain or the reply fails validation, the worker saves a fallback explanation.

The final completion limit is the smallest of 768 tokens, the task limit and eight tokens per usable second. Set `LLAMA_CPP_FINAL_REASONING_TOKENS` only if the server accepts `reasoning_budget_tokens`. The worker caps it at one quarter of the final completion limit.

### Troubleshooting

Join records by `turn_id` to trace a slow reply.

- In `logs/tool_calls.jsonl`, check `attempt_kind`, `category`, `ok` and `ms`. Count duplicate and blocked attempts separately from executed calculations.
- In worker logs, compare `stage=turn` fields `elapsed_ms`, `inference_calls`, `summary_inference_calls`, `calculator_failures`, `calculator_validation_failures` and `duplicates_prevented`. Validation failures are included in calculator failures.
- Check `finalization_reason` and `finalization_ms`. To calculate the fallback rate among finalizations, average `fallback` over turns with non-null `finalization_ms`.
- In bot logs, `stage=telegram_reply` reports `end_to_end_ms`, including queue time and delivery.

Run `python -m scripts.benchmark_calculator` for a scripted replay with real calculator subprocesses. Use `--duplicates` for repeated failures or `--invalid` for malformed arguments. Scripted timings measure local work only. Use `--live-final` to send just the final inference request to the configured model.

## Validation and benchmark

Run on the host in the project virtual environment:

```powershell
python -m unittest discover -s tests
python -m scripts.benchmark_context --fixture data/postman/ferryman.request.json
python -m scripts.benchmark_context --fixture data/postman/ferryman.request.json --server
```

The fixture remains private and uncommitted. The benchmark creates no persistent thread and executes no captured tools. The default uses an extractive fallback summary to measure reduction without inference. Add `--summarize` to permit summary generation against the configured model. That option may take several local-model calls for a long history.

The implementation checks include budget reservation, unavailable tokenizer, completed versus active reasoning, current-request preservation, original-history preservation, summary failure, discovery across graph rounds, artifact recovery after reopening SQLite, archive read bounds, task-local user/chat context, denied group profile schemas, and inference retries after a side effect. Existing memory, tool-history, media, queue, and reply tests remain in the suite.

### Implementation results (2026-12-12)

| Measurement | Captured request | Bounded request |
| --- | ---: | ---: |
| Serving model's template/tokenizer | 213,139 tokens | **5,086 tokens** |
| Conservative fallback estimator | 397,677 tokens | 11,090 tokens |
| Messages including system instructions | 319 | 3 |
| Exposed tool schemas including final reply | 22 | 5 |

Both benchmark runs preserved the latest user message and left the source payload unchanged. They used the explicitly labelled extractive fallback summary, not a generated summary or a live solution to the riddle. The updated registry contains 27 tools with compact wrappers and discovery/retrieval, but only 5 schemas were exposed. The measured text prompt meets the below-10,000 target; the conservative estimate remains below the 23,552 prompt allowance.

The original baseline had 33 passing tests; after review fixes the suite has **63 passing tests**, including retrieved-page preservation, offline tokenizer initialization, and isolated Postman capture. `git diff --check` also passed. Isolated live checks against the configured local server verified a valid summary JSON object, a direct `TelegramReply` call, and a full-agent response using the application's actual prompt and task defaults: one assistant message, a parsed `TelegramReply`, and `finish_reason=tool_calls`. An earlier custom-prompt smoke check with a smaller output allowance produced repetitive fallback text; answer quality is model-dependent and the application does not rewrite repeated prose. No Telegram message was sent by these checks.

### Changed files

Created: `agents/context_manager.py`, `agents/history.py`, `agents/token_budget.py`, `agents/tool_results.py`, `agents/tool_selector.py`, `configs/context.py`, `tests/test_context_management.py`, `scripts/benchmark_context.py`, and this document.

Updated: `agents/agent.py`, `agents/model_client.py`, `configs/settings.py`, `workers/queue.py`, `tools/firecrawl.py`, `tools/reminders.py`, `tools/turn.py`, `requirements.txt`, `.env.example`, `README.md`, `AGENTS.md`, `docs/architecture.md`, `skills/tools-usage/SKILL.md`, `tests/test_context_limits.py`, `tests/test_tool_history.py`, and `tests/test_memory.py`.

The pre-existing `scripts/export_postman.py` now captures requests through `ContextManager`, retaining saved summaries while bypassing new summary calls and inference. Regression tests in `tests/test_export_postman.py` verify capture and restoration of temporary overrides. The real `.env`, private fixture, durable memory, and production checkpoint databases were not rewritten.

## Migration and operations

- No database schema migration or data wipe is required. Added checkpoint fields have defaults, and existing summary events remain readable. Previously truncated or replaced historical content cannot be reconstructed automatically.
- Raw history, media, and full result artifacts now remain stored. Disk usage grows with conversation history; there is no automatic retention deletion.
- The new context diagnostics log only counts, decisions, pseudonymous chat identifiers, and timings. Provider token usage and prompt/generation speed are logged when supplied; missing speed values are null. Existing tool logging and LangSmith settings are unchanged.
- Profile and active-chat context use task-local variables, initialized for model and tool execution. Production still uses one queue worker and one Telegram polling process.
- Install requirements and restart the worker for host operation. For Docker, rebuild the worker image and recreate the worker during a maintenance window. Do not start a second polling process or worker.
- This implementation does not restart or deploy the running services.

Remaining limitations: deterministic routing may need a discovery round for unusual language or intent; fallback estimates can reject inputs that the true tokenizer would accept; media token estimates are not exact; summary generation adds latency under pressure and can fall back to explicitly incomplete excerpts. Overflows with no safely removable context return an error. The required `TelegramReply` strategy is retained for compatibility rather than changing the framework's final-answer protocol.
