"""Skills that ship with the library."""

from deepcrew.skills.builtin.code_exec import CodeExecutionSkill
from deepcrew.skills.builtin.summarize import SummarizeSkill
from deepcrew.skills.builtin.web_search import WebSearchSkill

__all__ = ["CodeExecutionSkill", "SummarizeSkill", "WebSearchSkill"]
