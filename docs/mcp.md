# MCP

The optional Model Context Protocol server exposes the knowledge base to compatible AI clients without giving them write access.

## Enable it

Set `RAG_MCP_ENABLED=true`. In a deployed environment, set `RAG_MCP_ALLOWED_HOSTS` to the public hostnames accepted for `/mcp`; do not leave host validation open behind a reverse proxy.

## Tools

The server provides read-only tools for knowledge-base search, grounded question answering, passage lookup, section lookup, document listing, and store information. The live tool schema at `/mcp` is authoritative because it supplies exact parameter names and types.

## Authentication and limits

`RAG_API_KEY`, when configured, protects MCP as it protects the HTTP API. MCP requests use the service's normal retrieval and generation path, so they can incur LLM cost. Treat each client as a trusted integration until per-client keys and spending limits are added.

MCP tools run in the public document scope, not a signed-in user?s private scope. `search_knowledge_base` and `ask_knowledge_base` default to hybrid retrieval and accept `top_k` and reranker controls; `ask_knowledge_base` also accepts `self_heal`. The other tools are `get_passage`, `get_section`, `list_documents`, and `knowledge_base_info`. `grounded` indicates that citations were returned; it is not an independent guarantee of faithfulness.
