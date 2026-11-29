"""LangChain typed lookup tools and an adapter over the existing RAG assistant."""
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from .transactions import identifier


class OrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    invoice_id: StrictStr = Field(description="Exact recorded invoice/order identifier, including leading zeros and cancellation prefix.")

    @field_validator("invoice_id")
    @classmethod
    def valid_id(cls, value):
        return identifier(value)


class InventoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    stock_code: StrictStr = Field(description="Exact recorded stock code, not a product description or inferred RetailMind SKU.")

    @field_validator("stock_code")
    @classmethod
    def valid_id(cls, value):
        return identifier(value)


class KnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: StrictStr = Field(min_length=1, max_length=1000, description="Self-contained policy/product question, with clarified product context.")

    @field_validator("question")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Knowledge question must be nonempty.")
        return value.strip()


def build_tools(lookups, rag):
    def knowledge(question):
        result = rag.answer(question)
        # Retain validated RAG citations with their original chunk/document IDs and passages.
        return {key: value for key, value in result.items() if key in (
            "status", "answer", "citations", "semantic_support_verified", "citation_validation", "error_code")}

    tools = [
        StructuredTool.from_function(lookups.lookup_order, name="lookup_order", args_schema=OrderArgs,
            description="Read exact invoice transaction lines. Requires an invoice ID from the user or this session. Transaction records are not live delivery tracking. Fulfillment is unavailable unless a separate as-of status snapshot is supplied."),
        StructuredTool.from_function(lookups.lookup_inventory, name="lookup_inventory", args_schema=InventoryArgs,
            description="Read an exact stock code. Current availability is unavailable without a supplied as-of inventory snapshot. Historical sales/negative quantities never establish stock on hand. Do not guess a code from a name."),
        StructuredTool.from_function(knowledge, name="ask_knowledge", args_schema=KnowledgeArgs,
            description="Ask the existing grounded RAG assistant about product features or store policies. Returns its validated citation labels/passages or a clear failure/abstention. It cannot report live order or inventory facts."),
    ]
    registry = {tool.name: tool for tool in tools}
    return registry, [convert_to_openai_tool(tool) for tool in tools]
