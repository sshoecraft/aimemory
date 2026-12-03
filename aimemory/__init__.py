"""aimemory: memory that learns, for agent and assistant projects.

Four layers, and a learning loop over them:

  1 events      append-only observations, code-written; every user turn verbatim
  2 assertions  the user's own words, attributed, invalidate-never-delete
  3 retrieval   Cue -> pluggable rankers -> reciprocal-rank fusion
  4 injection   token budget, pinned tier -> memory block

  learning      episodes record what was injected; code-verified outcomes are
                credited to it; a counting stage and a small neural network
                aimemory owns decide what is worth showing next time.

aimemory never sends requests of its own to a language model. See
docs/architecture.md.

Two services ship alongside the library and are not imported here:

  aimemory-proxy       OpenAI/Anthropic HTTP proxy and memory service
  aimemory-mcp         stdio MCP server
  aimemory-extractor   the optional extractor daemon, one per system
"""

__version__ = "0.16.0"

from . import embed, producers, rankers
from .api import MemorySystem, Written, open_memory
from .backends import HTTPBackend, LlamaCppBackend
from .capture import Captured
from .config import Config
from .conversation import Conversation, Turn
from .inject import Injector
from .producers import OutcomeRules, Producer, RuleProducer
from .store import (ATTRIBUTIONS, BUSY_TIMEOUT_MS, Cue, Memory, Store, ThreadStores,
                    fold_confidence)

__all__ = [
    "MemorySystem", "open_memory", "Written", "Conversation", "Turn", "Captured",
    "Config", "Store", "ThreadStores", "Cue", "Memory", "Injector",
    "HTTPBackend", "LlamaCppBackend",
    "Producer", "RuleProducer", "OutcomeRules",
    "ATTRIBUTIONS", "BUSY_TIMEOUT_MS",
    "embed", "rankers", "producers", "fold_confidence", "__version__",
]
