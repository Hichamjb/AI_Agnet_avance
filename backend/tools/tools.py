import copy
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from ..mcp_servers.servers import get_mcp_server_config


async def create_tools():
    server = get_mcp_server_config()
    client = MultiServerMCPClient(server)
    tools = await client.get_tools()
    return tools


async def info_tools():
    tools = await create_tools()
    return [
        {"name": tool.name, "description": tool.description}
        for tool in tools
    ]


def _wrap_tool_with_context(mcp_tool) -> StructuredTool:
    """
    Injecte automatiquement thread_id et user_id depuis config['configurable']
    sans exposer ces paramètres techniques au LLM.
    """
    raw_schema = mcp_tool.args_schema if isinstance(mcp_tool.args_schema, dict) else {}
    schema = copy.deepcopy(raw_schema)
    props = schema.get("properties", {})

    has_thread_id = "thread_id" in props
    has_user_id = "user_id" in props

    # Retire thread_id et user_id du schéma visible par le LLM
    props.pop("thread_id", None)
    props.pop("user_id", None)
    if "required" in schema and isinstance(schema["required"], list):
        schema["required"] = [
            field for field in schema["required"]
            if field not in ("thread_id", "user_id")
        ]

    async def _invoke_with_runtime_context(config: RunnableConfig, **kwargs):
        configurable = (config or {}).get("configurable", {})
        if has_thread_id and not kwargs.get("thread_id"):
            kwargs["thread_id"] = configurable.get("thread_id", "test_thread")
        if has_user_id and not kwargs.get("user_id"):
            kwargs["user_id"] = configurable.get("user_id", "hicham")
        return await mcp_tool.ainvoke(kwargs)

    return StructuredTool(
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=schema,
        coroutine=_invoke_with_runtime_context,
    )


async def create_tools_memory():
    client2 = MultiServerMCPClient(
        {
            "Long_memory": {
                "transport": "sse",
                "url": "http://127.0.0.1:8001/sse",
            }
        }
    )
    raw_tools = await client2.get_tools()
    return [_wrap_tool_with_context(tool) for tool in raw_tools]