"""The model client and the agent that calls it."""

from agents.agent import (
    LlamaCppError,
    build_agent,
    complete_chat,
    ensure_model_available,
)
from agents.model_client import client

__all__ = [
    "LlamaCppError",
    "build_agent",
    "complete_chat",
    "ensure_model_available",
    "client",
]
