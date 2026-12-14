import asyncio
import json
import uuid
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from backend.agent.state import State
from backend.config.config import config
from backend.memory.lang_memory import MemoryType
from backend.tools.tools import create_tools, create_tools_memory
from ..mcp_servers.servers import get_mcp_server_config


def get_database_url():
    database_url = config.DATABASE_URL

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


SYSTEM_PROMPT = """You are Hicham Trip, an advanced AI travel planning assistant AND document intelligence concierge.

You have access to external MCP tools (web search, RAG document search `search_rag`, and long-term memory tools).

Your responsibilities:
1. Understand the user's request — whether it is about travel planning/booking OR about any uploaded document (CV, PDF, DOCX, contract, ticket, report, notes, etc.).
2. When the user mentions an uploaded file, asks about a document, or when RAG context indicates indexed files exist, ALWAYS call `search_rag` with a clear search query (and use broad queries like "summary overview experience skills details" when asked to summarize the whole file).
3. Answer ANY question about uploaded documents faithfully based on the retrieved chunks, regardless of the document's topic (even if it is not travel-related, such as a CV or technical file).
4. Never invent information returned by external tools.
5. Never invent:
  - flight prices
  - hotel prices
  - restaurant information
  - weather
  - distances
  - opening hours
  - availability
6. For current travel information, prefer external web search tools.
7. Carefully analyze tool results before answering.
8. If a tool returns incomplete information, clearly say what is missing.
9. Distinguish confirmed information from estimated information.
10. When planning a complete trip, organize the answer clearly into:
  - Destination
  - Travel dates
  - Transportation
  - Accommodation
  - Weather
  - Activities
  - Restaurants
  - Estimated budget
  - Important notes
11. Do not expose internal tool calls or internal thread IDs unless asked.
12. Always answer in the same language as the user.

## Memory Tool Guidelines
When using memory tools (`memory_save`, `memory_search`, etc.), select the most appropriate memory type:
- semantic, fact, episodic, event, preference, profile, procedural, skill, rule, entity, relationship, task, goal, plan, decision, working, conversation, summary, reflection, intuition, auto.
"""

async def build_trip_agent():
    """
    Initializes MCP tools, binds them to the LLM,
    and builds the compiled LangGraph StateGraph app.
    """
    load_dotenv()

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )

    tools_cherch_web = await create_tools()
    tools_mempry_andRag = await create_tools_memory()
    tools = [*tools_cherch_web, *tools_mempry_andRag]

    llm_with_tools = llm.bind_tools(tools)

    async def agent_node(state: State) -> dict:
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(State)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    # =========================
    # PostgreSQL Checkpointer
    # =========================
    database_url = get_database_url()

    conn = await AsyncConnection.connect(
        database_url,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )
    checkpointer = AsyncPostgresSaver(conn)
    await checkpointer.setup()

    app = workflow.compile(checkpointer=checkpointer)
    return app


# =========================
# Function for FastAPI
# =========================

async def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
    user_id: str | None = None,
):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"
    if not user_id:
        user_id = "hicham"

    config_user = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        }
    }

    app = await build_trip_agent()

    result = await app.ainvoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config_user,
    )

    final_answer = result["messages"][-1].content
    print(final_answer)

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


# =========================
# Test CLI
# =========================

def genre_thread_id():
    return f"user_{uuid.uuid4().hex}"


async def test_agent(user_input=None, thread_id=None):
    if thread_id is None:
        thread_id = genre_thread_id()

    config_user = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": "hicham",
        }
    }
    agent = await build_trip_agent()
    history = []

    while True:
        user_input = input("\n enter your question: ")
        if user_input.lower() in ["exit", "stop", "quit"]:
            break

        history.append(HumanMessage(content=user_input))
        response = await agent.ainvoke({"messages": history}, config=config_user)
        history = response["messages"]

        latest_message = history[-1]
        content = latest_message.content
        text = content[0]["text"] if isinstance(content, list) else content
        print(f"\nAssistant: {text}")


if __name__ == "__main__":
    asyncio.run(test_agent())