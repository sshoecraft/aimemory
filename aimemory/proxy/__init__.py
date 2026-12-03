"""Memory-injecting proxy and memory service for OpenAI/Anthropic endpoints.

    aimemory-proxy --upstream http://localhost:8000
    # client base URL: http://<this-host>:8080/i/<identity>/v1

Design notes in docs/proxy.md. The load-bearing ones:

- The system prompt is never modified. Injection goes on the end of the last
  user message, so everything before it stays a valid cache prefix.
- The block is rebuilt in full every turn: the client never sees the proxy's
  edit and resends its own transcript, so there is nothing to diff against.
- The proxy never sends a request of its own upstream.
"""

from ..recall import build_block
from .identity import Identities, normalize
from .server import Proxy, serve

__all__ = ["Proxy", "serve", "Identities", "build_block", "normalize"]
