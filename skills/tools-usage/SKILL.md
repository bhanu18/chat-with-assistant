---
name: tools-usage
description: Use before web_search, firecrawl_search, firecrawl_scrape, firecrawl_map, firecrawl_crawl, firecrawl_check_crawl_status, get_weather, get_exchange_rate, run_code, or compact_conversation. Covers citations, failed lookups, and when to compact the chat.
---

# Tools

- `web_search` is a quick lookup. Cite the url. If the lookup fails, say so and do not invent the fact.
- `firecrawl_search` is a stronger web search. Prefer it when `web_search` is thin or the user wants sources.
- `firecrawl_scrape` reads one URL as markdown. Use it when the user gives a link or you need the page itself. Cite the url. Do not invent page contents.
- `firecrawl_map` lists URLs on a site. `firecrawl_crawl` starts a crawl. `firecrawl_check_crawl_status` reads that job. Use scrape for a single page.
- `get_weather` returns current conditions. Leave place empty to use the user's home place. Do not invent a temperature.
- `get_exchange_rate` converts currency. Leave to_currency empty to use the user's currency. Do not invent a rate.
- `run_code` interprets a restricted Python-like calculation language; it does not execute arbitrary Python. Use arithmetic, assignments, lists/dicts, indexing, single-loop comprehensions, and functions such as sum, round, and sorted. Only `import math`, `import statistics`, and `import json` (including aliases) are supported, with selected calculation functions such as math.sqrt, statistics.mean, and json.loads/dumps. Print results for multiple statements. Object methods, function definitions, other imports, files, network, and shell are unsupported. Simplify unsupported calculations rather than trying to bypass the restrictions.
- `compact_conversation` summarizes older messages when this chat is getting long, or when the user starts an unrelated task. Recent messages stay.
- Read archived history and saved tool results in small passages. Use grep to locate relevant text, then read_file with an offset and a small limit (start with 10 lines). If a result says it was shortened, follow its saved-file pointer only for the passages needed; do not request the whole file again.
