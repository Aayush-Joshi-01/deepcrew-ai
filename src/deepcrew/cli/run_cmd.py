"""``deepcrew run``: execute a workflow described in YAML."""

from __future__ import annotations

import asyncio
from typing import Any

import yaml

from deepcrew.agent import Agent
from deepcrew.cli.yaml_schema import WorkflowYAML
from deepcrew.skills.builtin import CodeExecutionSkill, SummarizeSkill, WebSearchSkill
from deepcrew.workflow import WorkflowBuilder


def _load_builtin_tools() -> dict[str, Any]:
    """Return a registry of built-in tool-name → Skill instance."""
    return {
        "web_search": WebSearchSkill(),
        "summarize": SummarizeSkill(),
        "code_exec": CodeExecutionSkill(),
    }


async def run_workflow_file(
    path: str,
    input_text: str | None = None,
    stream: bool = True,
) -> None:
    """Load a YAML workflow file, validate it, and execute it."""
    spec = WorkflowYAML.model_validate(await asyncio.to_thread(_read_yaml, path))
    builder = _build_workflow(spec)
    run_input = input_text or spec.input or ""

    if stream:
        async for event in builder.stream(run_input):
            print(event.to_sse(), end="", flush=True)
    else:
        result = await builder.run(run_input)
        if result.final_output:
            print(result.final_output.text)


def _read_yaml(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_workflow(spec: WorkflowYAML) -> WorkflowBuilder:
    tool_registry = _load_builtin_tools()
    agents = {
        a.name: Agent(
            name=a.name,
            model=a.model,
            system_prompt=a.system_prompt,
            temperature=a.temperature,
            max_tokens=a.max_tokens,
            max_turns=a.max_turns,
            skills=[tool_registry[t] for t in a.tools if t in tool_registry],
        )
        for a in spec.agents
    }

    builder = WorkflowBuilder()
    for step in spec.workflow:
        if step.agent not in agents:
            raise ValueError(
                f"Workflow step {step.step!r} references unknown agent {step.agent!r}."
            )
        builder.add_agent(step.step, agents[step.agent], task=step.task)
    for step in spec.workflow:
        for dep in step.depends_on:
            builder.then(dep, step.step)
    return builder
