import copy
import os
from typing import Any, Dict, List, Optional

import certifi
from dotenv import load_dotenv
from fastmcp import Context, FastMCP
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.middleware import Middleware, MiddlewareContext

from backend.memory.lang_memory import MemoryType
from ..memory.lang_memory import memory
from ..rag.rag import retrieve_from_rag

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

mcp = FastMCP("Memory-RAG-Server")


# ============================================================
# REQUEST CONTEXT MIDDLEWARE
# ============================================================

class UserContextMiddleware(Middleware):
    async def on_request(
        self,
        context: MiddlewareContext,
        call_next,
    ):
        headers = get_http_headers() or {}
        user_id = headers.get("x-user-id", "hicham")
        thread_id = headers.get("x-thread-id", "test_thread")

        if context.fastmcp_context is not None:
            await context.fastmcp_context.set_state("user_id", user_id)
            await context.fastmcp_context.set_state("thread_id", thread_id)

        return await call_next(context)


mcp.add_middleware(UserContextMiddleware())


async def _resolve_thread_id(thread_id: Optional[str], ctx: Context | None) -> str:
    if thread_id and thread_id.strip():
        return thread_id.strip()
    if ctx is not None:
        state_val = await ctx.get_state("thread_id")
        if isinstance(state_val, str) and state_val.strip():
            return state_val.strip()
    return "test_thread"


async def _resolve_user_id(user_id: Optional[str], ctx: Context | None) -> str:
    if user_id and user_id.strip():
        return user_id.strip()
    if ctx is not None:
        state_val = await ctx.get_state("user_id")
        if isinstance(state_val, str) and state_val.strip():
            return state_val.strip()
    return "hicham"


# ============================================================
# TOOL 1 — RAG SEARCH (CORRIGÉ : async + retour str + thread_id)
# ============================================================

@mcp.tool
async def search_rag(
    query: str,
    k: int = 5,
    thread_id: Optional[str] = None,
    ctx: Context | None = None,
) -> str:
    """
    Search information inside documents uploaded by the user in the current conversation.
    Use this tool whenever the user asks any question about an uploaded file (CV, PDF, DOCX, ticket, guide, contract, etc.).
    """
    active_thread_id = await _resolve_thread_id(thread_id, ctx)

    return retrieve_from_rag(
        query=query,
        thread_id=active_thread_id,
        k=k,
    )


# ============================================================
# TOOL 2 — MEMORY SEARCH
# ============================================================

@mcp.tool
async def memory_search(
    query: str,
    top_k: int = 5,
    memory_types: Optional[list[str]] = None,
    user_id: Optional[str] = None,
    ctx: Context | None = None,
) -> list[dict]:
    """
    Search long-term memories relevant to a query.
    """
    active_user_id = await _resolve_user_id(user_id, ctx)

    results = memory.search_memories(
        query=query,
        user_id=active_user_id,
        memory_types=memory_types,
        top_k=top_k,
    )

    return [
        {
            "id": result.memory.id,
            "content": result.memory.content,
            "memory_type": result.memory.memory_type,
            "score": result.score,
            "importance": result.memory.importance_score,
            "confidence": result.memory.confidence_score,
        }
        for result in results
    ]


# ============================================================
# TOOL 3 — MEMORY SAVE
# ============================================================

@mcp.tool
async def memory_save(
    content: str,
    memory_type: str = "auto",
    user_id: Optional[str] = None,
    ctx: Context | None = None,
) -> dict:
    """
    Save durable user-specific information into long-term memory.
    """
    active_user_id = await _resolve_user_id(user_id, ctx)

    result = memory.add_memory(
        content=content,
        user_id=active_user_id,
        memory_type=memory_type,
        source_type="agent",
    )

    return {
        "success": True,
        "memory_id": result.id,
        "content": result.content,
        "memory_type": result.memory_type,
        "importance": result.importance_score,
        "confidence": result.confidence_score,
    }


# ============================================================
# TOOL 4 — MEMORY CONTEXT
# ============================================================

@mcp.tool
async def memory_context(
    query: str,
    max_tokens: int = 1000,
    top_k: int = 10,
    user_id: Optional[str] = None,
    ctx: Context | None = None,
) -> str:
    """
    Build an LLM-ready context from long-term memories.
    """
    active_user_id = await _resolve_user_id(user_id, ctx)

    return memory.build_context(
        query=query,
        user_id=active_user_id,
        max_tokens=max_tokens,
        top_k=top_k,
    )


# ============================================================
# TOOLS — MEMORY METADATA
# ============================================================

@mcp.tool
def memory_get_types() -> List[Dict[str, str]]:
    """Return all available long-term memory types and their descriptions."""
    return MemoryType.get_llm_descriptions()


@mcp.tool
def memory_get_values() -> List[str]:
    """Return all available memory type values, including AUTO."""
    return MemoryType.all_values()


@mcp.tool
def memory_get_type_description(memory_type: str) -> str:
    """Return the description of a specific memory type."""
    return MemoryType.get_description(memory_type)


@mcp.tool
def memory_get_schema() -> Dict[str, Any]:
    """Return the JSON schema used to select a memory type."""
    return MemoryType.get_llm_schema()


if __name__ == "__main__":
    mcp.run(
        transport="sse",
        host="127.0.0.1",
        port=8001,
    )