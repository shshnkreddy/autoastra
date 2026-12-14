"""The problem author's specification, fitness evaluator, and software image."""

from dataclasses import dataclass, field
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol


class FitnessFunction(Protocol):
    def __call__(self, solution_path: Path, *, split: str, seed: int) -> float: ...


class _TaskOptions:
    image: str
    run_config: dict

    def resolve_run_config(self, overrides=None):
        """Combine task defaults with explicit run settings, preserving null limits."""
        if not isinstance(self.run_config, Mapping):
            raise TypeError('Task run_config must be a mapping')
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TypeError('run_config must be a mapping')
        return {**self.run_config, **(overrides or {})}

    def __post_init__(self):
        if (not isinstance(self.image, str) or not self.image
                or self.image.startswith("-")
                or any(character.isspace() or ord(character) < 32 for character in self.image)):
            raise ValueError("image must be a Docker image name, ID, or digest reference")


@dataclass
class Task(_TaskOptions):
    task_spec: dict
    fitness_fn: FitnessFunction
    image: str
    context_files: dict[str, str] = field(default_factory=dict)
    starter: str | None = None
    run_config: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BuildTask(_TaskOptions):
    """Implement a supplied specification in one file for later, external evaluation."""

    prompt: str
    specification: str
    starter: str
    image: str
    filename: str = "final_solution.py"
    name: str = "build"
    context_files: dict[str, str] = field(default_factory=dict)
    run_config: dict = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        for key in ('prompt', 'specification', 'name', 'filename'):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{key} must be nonempty text')
        if not isinstance(self.starter, str):
            raise TypeError('starter must be text')
        if (Path(self.filename).name != self.filename or self.filename in ('.', '..')
                or '\\' in self.filename or any(ord(c) < 32 for c in self.filename)):
            raise ValueError('filename must be a single workspace filename')

    @property
    def task_spec(self):
        return {'name': self.name, 'filename': self.filename, 'mode': 'build'}

    def resolve_run_config(self, overrides=None):
        config = super().resolve_run_config(overrides)
        if ('selection' in config or 'evaluation_timeout_seconds' in config
                or config.get('max_evaluations', 0) != 0):
            raise ValueError('Build tasks do not support evaluation or selection settings')
        return {'time_seconds': 600, **config, 'max_evaluations': 0}
