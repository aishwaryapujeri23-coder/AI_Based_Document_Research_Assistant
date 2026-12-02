"""Tool registry. To add a tool: create a module exposing build(ctx) -> ToolDefinition and list it here."""

from mcp_server.context import ToolContext
from mcp_server.tools import calculator, database_query, document_metadata, search_documents
from mcp_server.tools.base import ToolDefinition

_MODULES = (search_documents, calculator, document_metadata, database_query)


def build_tools(ctx: ToolContext) -> list[ToolDefinition]:
    return [module.build(ctx) for module in _MODULES]
