"""A process-wide registry of skills by name."""

from __future__ import annotations

from typing import ClassVar

from deepcrew.skills.base import Skill


class SkillRegistry:
    """Class-level registry for named skills."""

    _registry: ClassVar[dict[str, Skill]] = {}

    @classmethod
    def register(cls, skill: Skill) -> None:
        """Add a skill, replacing any with the same name."""
        cls._registry[skill.name] = skill

    @classmethod
    def get(cls, name: str) -> Skill | None:
        """The skill with this name, or None."""
        return cls._registry.get(name)

    @classmethod
    def list_all(cls) -> list[Skill]:
        """Every registered skill."""
        return list(cls._registry.values())

    @classmethod
    def clear(cls) -> None:
        """Forget every skill."""
        cls._registry.clear()
