"""Day 22 state contracts, merge rules and per-request shared execution budgets."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from src.assistant.llm_client import LLMError
from src.rag.corpus import bounded_int
from .transactions import identifier

SPECIALIST_TOOLS = {"support": ("ask_knowledge",), "order": ("lookup_order",), "inventory": ("lookup_inventory",)}


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: StrictStr = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    agent: Literal["support", "order", "inventory"]
    invoice_id: StrictStr | None = None
    stock_codes: list[StrictStr] = Field(default_factory=list, max_length=3)
    question: StrictStr | None = Field(default=None, max_length=1000)
    depends_on: list[StrictStr] = Field(default_factory=list, max_length=6)
    from_order: StrictStr | None = None

    @field_validator("invoice_id")
    @classmethod
    def valid_invoice(cls, value):
        return identifier(value) if value is not None else None

    @field_validator("stock_codes")
    @classmethod
    def valid_stocks(cls, values):
        normalized = [identifier(value) for value in values]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Stock codes must be distinct.")
        return normalized

    @model_validator(mode="after")
    def enforce_specialty(self):
        if self.agent == "support" and (self.invoice_id is not None or self.stock_codes or self.from_order):
            raise ValueError("Support tasks cannot carry lookup arguments.")
        if self.agent == "order" and (self.stock_codes or self.from_order or self.question is not None):
            raise ValueError("Order tasks accept only an invoice ID.")
        if self.agent == "inventory" and (self.invoice_id is not None or self.question is not None):
            raise ValueError("Inventory tasks accept only stock codes/from_order.")
        if self.from_order and (self.stock_codes or self.from_order not in self.depends_on):
            raise ValueError("Derived inventory requires an explicit order dependency and no guessed codes.")
        if len(set(self.depends_on)) != len(self.depends_on) or self.id in self.depends_on:
            raise ValueError("Invalid task dependencies.")
        return self


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    destination: Literal["support", "order", "inventory", "clarify", "finish"]
    task_id: StrictStr | None = None

    @model_validator(mode="after")
    def valid_destination(self):
        if (self.destination in SPECIALIST_TOOLS) != (self.task_id is not None):
            raise ValueError("Specialist destinations require task_id; finish/clarify do not.")
        return self


class InitialPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tasks: list[Task] = Field(max_length=6)
    decision: Decision

    @model_validator(mode="after")
    def valid_graph(self):
        tasks = {task.id: task for task in self.tasks}
        if len(tasks) != len(self.tasks) or (not tasks and self.decision.destination != "clarify"):
            raise ValueError("Use unique tasks, or clarify an empty request.")
        for task in self.tasks:
            if any(parent not in tasks for parent in task.depends_on):
                raise ValueError("Unknown dependency.")
            if task.from_order and tasks[task.from_order].agent != "order":
                raise ValueError("from_order must name an order task.")
        def visit(key, pending):
            if key in pending:
                raise ValueError("Cyclic task plan.")
            for parent in tasks[key].depends_on:
                visit(parent, pending | {key})
        for key in tasks:
            visit(key, set())
        signatures = [(t.agent, t.invoice_id, tuple(sorted(t.stock_codes)), t.question, t.from_order) for t in self.tasks]
        if len(set(signatures)) != len(signatures):
            raise ValueError("Duplicate/no-progress planned tasks.")
        return self


@dataclass(frozen=True)
class WorkflowLimits:
    graph_steps: int = 18
    supervisor_decisions: int = 8
    specialist_visits: int = 6
    visits_per_specialist: int = 3
    tool_calls: int = 8
    model_calls: int = 20
    context_bytes: int = 16000
    output_chars: int = 6000

    def __post_init__(self):
        for name, low, high in (("graph_steps", 3, 40), ("supervisor_decisions", 1, 12),
            ("specialist_visits", 1, 12), ("visits_per_specialist", 1, 6), ("tool_calls", 1, 24),
            ("model_calls", 1, 40), ("context_bytes", 8000, 32000), ("output_chars", 1000, 10000)):
            bounded_int(getattr(self, name), name, low, high)


class BudgetExceeded(LLMError):
    def __init__(self):
        super().__init__("workflow_budget", "The shared workflow execution budget was exhausted.")


@dataclass
class RunBudget:
    limits: WorkflowLimits
    usage: dict = field(default_factory=lambda: {"graph_steps": 0, "supervisor_decisions": 0,
        "specialist_visits": 0, "tool_calls": 0, "model_calls": 0})
    visits: dict = field(default_factory=dict)
    exceeded: bool = False

    def consume(self, key):
        if self.usage[key] >= getattr(self.limits, key):
            self.exceeded = True
            raise BudgetExceeded()
        self.usage[key] += 1

    def enter_specialist(self, role):
        if self.visits.get(role, 0) >= self.limits.visits_per_specialist:
            self.exceeded = True
            raise BudgetExceeded()
        self.consume("specialist_visits")
        self.visits[role] = self.visits.get(role, 0) + 1

    def snapshot(self):
        return {**self.usage, "visits_by_specialist": dict(self.visits), "exceeded": self.exceeded}


class BudgetedClient:
    """Intercept all remote LLM entry points, including nested RAG calls."""
    def __init__(self, client, budget):
        self.base, self.budget = client, budget
        self.model = getattr(client, "model", "injected_client")

    def is_configured(self):
        return self.base.is_configured()

    def generate_messages(self, *args, **kwargs):
        self.budget.consume("model_calls")
        return self.base.generate_messages(*args, **kwargs)

    def complete_with_tools(self, *args, **kwargs):
        self.budget.consume("model_calls")
        return self.base.complete_with_tools(*args, **kwargs)

    def generate(self, *args, **kwargs):
        self.budget.consume("model_calls")
        return self.base.generate(*args, **kwargs)


@dataclass(frozen=True)
class RequestFacts:
    request_id: str
    session_id: str
    question: str
    history: tuple[tuple[str, str], ...]


def merge_once(left, right):
    if set(left or {}) & set(right or {}):
        raise ValueError("A specialist cannot overwrite an existing task outcome.")
    return {**(left or {}), **(right or {})}


def append_events(left, right):
    return list(left or []) + list(right or [])


class WorkflowState(TypedDict, total=False):
    request: RequestFacts
    budget: RunBudget
    plan: list[dict]
    outcomes: Annotated[dict[str, dict], merge_once]
    events: Annotated[list[dict], append_events]
    identifiers: Annotated[list[dict], append_events]
    route: str
    active_task: str | None
    stop_reason: str | None
    result: dict[str, Any]
