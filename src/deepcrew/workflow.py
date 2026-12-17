"""Explicit DAGs of agents."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import Any

from deepcrew.agent import Agent
from deepcrew.checkpoint import Checkpoint, Checkpointer
from deepcrew.exceptions import CheckpointError, WorkflowError
from deepcrew.logging_config import elapsed_ms, get_logger
from deepcrew.observability import ObservabilityConfig, workflow_step_span
from deepcrew.runner import resume_agent, run_agent
from deepcrew.stream import StreamPolicy, filter_stream, make_error_event, queue_to_stream
from deepcrew.types import AgentResult, EventType, StreamEvent, WorkflowResult
from deepcrew.usage import usage_scope

log = get_logger("workflow")


@dataclass
class _WorkflowNode:
    name: str
    agent: Agent
    task_template: str | Callable[[dict[str, Any]], str]


@dataclass
class _Checkpoints:
    """Where a resumable workflow run keeps its state: one agent run per node."""

    checkpointer: Checkpointer
    run_id: str

    @classmethod
    async def open(
        cls, checkpointer: Checkpointer | None, run_id: str | None, initial_input: str
    ) -> _Checkpoints | None:
        """Start or rejoin a run; None without a checkpointer."""
        if checkpointer is None:
            return None
        if not run_id:
            raise CheckpointError("Pass run_id with a checkpointer, so the run can be resumed.")
        first = await checkpointer.latest(run_id)
        if first is None:
            state = {"workflow_input": initial_input}
            await checkpointer.save(Checkpoint(run_id=run_id, state=state))
        elif first.state.get("workflow_input") != initial_input:
            raise CheckpointError(f"Run {run_id!r} was started with a different input.")
        return cls(checkpointer, run_id)


class WorkflowBuilder:
    """
    Build an explicit DAG (directed acyclic graph) of agents.

    Each node is an Agent with a task template. Edges define dependencies:
    a successor node only runs after all its predecessors complete, and
    their outputs are available as template variables.

    Nodes at the same "level" (no pending dependencies between each other)
    run in parallel automatically.

    Example
    -------
    ::

        workflow = (
            WorkflowBuilder()
            .add_agent("research", researcher, task="{input}")
            .add_agent("code", coder, task="{input}")
            .add_agent("report", writer, task=(
                "Combine this research:\\n{research}\\n\\n"
                "And this code:\\n{code}\\n\\n"
                "Into a final report."
            ))
            .then("research", "report")
            .then("code", "report")
        )

        result = await workflow.run("Build a web scraper for news sites")
        print(result.final_output.text)
    """

    def __init__(self, observability: ObservabilityConfig | None = None) -> None:
        self._nodes: dict[str, _WorkflowNode] = {}
        self._deps: dict[str, set[str]] = {}
        self._observability = observability

    def add_agent(
        self,
        name: str,
        agent: Agent,
        task: str | Callable[[dict[str, Any]], str] = "{input}",
    ) -> WorkflowBuilder:
        """
        Add a named agent node to the workflow.

        Parameters
        ----------
        name:
            Unique node name.
        agent:
            The Agent to run at this node.
        task:
            Task string or callable.

            If a **string**, it is a Python format string where:
            - ``{input}`` is the initial user input passed to ``run()``
            - ``{node_name}`` is the text output of any predecessor node

            If a **callable**, it receives a dict with keys ``"input"`` and
            one key per completed predecessor node (value = their output text).
            It should return the task string.
        """
        if name in self._nodes:
            raise WorkflowError(f"Node {name!r} already exists in this workflow")
        self._nodes[name] = _WorkflowNode(name=name, agent=agent, task_template=task)
        self._deps.setdefault(name, set())
        return self

    def then(self, predecessor: str, successor: str) -> WorkflowBuilder:
        """
        Declare that ``successor`` must run after ``predecessor`` completes.

        The predecessor's output text becomes available as ``{predecessor}``
        in the successor's task template.
        """
        if predecessor not in self._nodes:
            raise WorkflowError(f"Unknown node {predecessor!r}. Add it before creating edges.")
        if successor not in self._nodes:
            raise WorkflowError(f"Unknown node {successor!r}. Add it before creating edges.")
        self._deps.setdefault(successor, set()).add(predecessor)
        return self

    async def run(
        self,
        initial_input: str,
        context: dict[str, Any] | None = None,  # pylint: disable=unused-argument  # reserved
        *,
        checkpointer: Checkpointer | None = None,
        run_id: str | None = None,
    ) -> WorkflowResult:
        """
        Execute the workflow and return the complete result.

        With ``checkpointer`` and ``run_id``, calling this again after a failure
        or restart continues the same run: finished nodes return their saved
        answers and an interrupted node resumes where it stopped.
        """
        self._validate()
        checkpoints = await _Checkpoints.open(checkpointer, run_id, initial_input)
        levels = _topological_levels(self._nodes, self._deps)
        outputs: dict[str, AgentResult] = {}

        with usage_scope() as ledger:
            for level in levels:
                tasks = [
                    _run_node(
                        self._nodes[name],
                        initial_input,
                        outputs,
                        observability=self._observability,
                        checkpoints=checkpoints,
                    )
                    for name in level
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for name, result in zip(level, results, strict=False):
                    if isinstance(result, BaseException):
                        raise result
                    outputs[name] = result

        sink = _find_sink(self._nodes, self._deps)
        return WorkflowResult(
            outputs=outputs,
            final_output=outputs.get(sink) if sink else None,
            total_input_tokens=sum(r.input_tokens for r in outputs.values()),
            total_output_tokens=sum(r.output_tokens for r in outputs.values()),
            usage_by_source=ledger.snapshot(),
        )

    def stream(
        self,
        initial_input: str,
        context: dict[str, Any] | None = None,  # pylint: disable=unused-argument  # reserved
        *,
        policy: StreamPolicy | None = None,
        checkpointer: Checkpointer | None = None,
        run_id: str | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Execute the workflow, streaming events in real time.

        ``policy`` filters which event types are yielded (see
        :class:`StreamPolicy`); it is a view over the stream only and never
        affects execution. ``checkpointer`` and ``run_id`` work as in :meth:`run`.
        """
        self._validate()
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        task = asyncio.create_task(self._run_streaming(initial_input, queue, checkpointer, run_id))
        stream = queue_to_stream(queue, task)
        if policy is not None:
            stream = filter_stream(stream, policy)
        return stream

    async def _run_streaming(
        self,
        initial_input: str,
        queue: asyncio.Queue[StreamEvent | None],
        checkpointer: Checkpointer | None,
        run_id: str | None,
    ) -> None:
        try:
            checkpoints = await _Checkpoints.open(checkpointer, run_id, initial_input)
            levels = _topological_levels(self._nodes, self._deps)
            outputs: dict[str, AgentResult] = {}
            with usage_scope() as ledger:
                for number, level in enumerate(levels, start=1):
                    if not await self._stream_level(
                        number, level, initial_input, outputs, queue, checkpoints
                    ):
                        return

            sink = _find_sink(self._nodes, self._deps)
            final_text = outputs[sink].text if sink and sink in outputs else ""
            log.info("workflow done", event="done", n_nodes=len(outputs))
            data = {"final_text": final_text, "usage": ledger.dump()}
            await queue.put(StreamEvent(EventType.DONE, data, "workflow"))
        except Exception as exc:  # pylint: disable=broad-exception-caught  # becomes an event
            log.exception("workflow failed", event="error")
            await queue.put(make_error_event("workflow", str(exc)))
        finally:
            await queue.put(None)

    async def _stream_level(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        number: int,
        level: list[str],
        initial_input: str,
        outputs: dict[str, AgentResult],
        queue: asyncio.Queue[StreamEvent | None],
        checkpoints: _Checkpoints | None,
    ) -> bool:
        """Run one level's nodes in parallel. False if one of them failed."""
        log.debug("level start", event="step_start", dag_level=number, nodes=list(level))
        started = time.perf_counter()
        for name in level:
            log.info("step start", event="step_start", node=name)
            await queue.put(StreamEvent(EventType.STEP_START, {"node": name}, name))

        results = await asyncio.gather(
            *[
                _run_node(
                    self._nodes[name],
                    initial_input,
                    outputs,
                    queue=queue,
                    observability=self._observability,
                    checkpoints=checkpoints,
                )
                for name in level
            ],
            return_exceptions=True,
        )
        for name, result in zip(level, results, strict=False):
            if isinstance(result, BaseException):
                await queue.put(make_error_event(name, str(result)))
                return False
            outputs[name] = result
            log.info("step done", event="step_done", node=name)
            await queue.put(StreamEvent(EventType.STEP_DONE, {"node": name}, name))
        log.debug(
            "level done", event="step_done", dag_level=number, duration_ms=elapsed_ms(started)
        )
        return True

    def _validate(self) -> None:
        if not self._nodes:
            raise WorkflowError("Workflow has no nodes. Add agents with add_agent().")
        if _has_cycle(self._nodes, self._deps):
            raise WorkflowError("Workflow DAG contains a cycle.")


# ---------------------------------------------------------------------------
# DAG helpers
# ---------------------------------------------------------------------------


async def _run_node(
    node: _WorkflowNode,
    initial_input: str,
    outputs: dict[str, AgentResult],
    *,
    queue: asyncio.Queue[StreamEvent | None] | None = None,
    observability: ObservabilityConfig | None = None,
    checkpoints: _Checkpoints | None = None,
) -> AgentResult:
    task_str = _resolve_task(node.task_template, initial_input, outputs)
    checkpointer = checkpoints.checkpointer if checkpoints else None
    child_id = f"{checkpoints.run_id}:{node.name}" if checkpoints else None
    with workflow_step_span(observability, node.name):
        if checkpointer and child_id and await checkpointer.latest(child_id):
            return await resume_agent(
                node.agent,
                child_id,
                checkpointer=checkpointer,
                queue=queue,
                agent_id=node.name,
                observability=observability,
            )
        return await run_agent(
            node.agent,
            [{"role": "user", "content": task_str}],
            queue=queue,
            agent_id=node.name,
            observability=observability,
            checkpointer=checkpointer,
            run_id=child_id,
        )


def _resolve_task(
    template: str | Callable[[dict[str, Any]], str],
    initial_input: str,
    outputs: dict[str, AgentResult],
) -> str:
    ctx: dict[str, Any] = {"input": initial_input}
    ctx.update({k: v.text for k, v in outputs.items()})
    if callable(template):
        return template(ctx)
    try:
        return template.format_map(ctx)
    except KeyError as exc:
        raise WorkflowError(
            f"Task template references {exc} but that node has not run yet. "
            "Add a .then() edge to declare the dependency."
        ) from exc


def _topological_levels(
    nodes: dict[str, Any],
    deps: dict[str, set[str]],
) -> list[list[str]]:
    """Kahn's algorithm — returns nodes grouped into parallel execution levels."""
    in_degree = {name: len(deps.get(name, set())) for name in nodes}
    levels: list[list[str]] = []

    while True:
        ready = [n for n, deg in in_degree.items() if deg == 0]
        if not ready:
            break
        levels.append(sorted(ready))
        for name in ready:
            del in_degree[name]
        # Reduce in-degree for nodes that depended on any completed node
        for succ, succ_deps in deps.items():
            if succ in in_degree:
                remaining = succ_deps & in_degree.keys()
                in_degree[succ] = len(remaining)

    return levels


def _find_sink(
    nodes: dict[str, Any],
    deps: dict[str, set[str]],
) -> str | None:
    """Return the node that no other node depends on (the final output node)."""
    all_predecessors: set[str] = set()
    for preds in deps.values():
        all_predecessors.update(preds)
    sinks = [n for n in nodes if n not in all_predecessors]
    return sinks[-1] if sinks else None


def _has_cycle(
    nodes: dict[str, Any],
    deps: dict[str, set[str]],
) -> bool:
    levels = _topological_levels(nodes, deps)
    visited = {n for level in levels for n in level}
    return len(visited) != len(nodes)
