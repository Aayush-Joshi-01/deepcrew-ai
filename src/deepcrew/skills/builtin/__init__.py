"""Skills that ship with the library."""

from .code_exec import CodeExecutionSkill
from .summarize import SummarizeSkill
from .web_search import WebSearchSkill

__all__ = ["CodeExecutionSkill", "SummarizeSkill", "WebSearchSkill"]
