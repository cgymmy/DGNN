"""Small registry used by the command-line entrypoint and user extensions."""

from __future__ import annotations

from typing import Callable

from .base import Equation


EquationFactory = Callable[..., Equation]
_REGISTRY: dict[str, EquationFactory] = {}


def register_equation(name: str):
    def decorator(factory: EquationFactory):
        if name in _REGISTRY:
            raise KeyError(f"Equation '{name}' is already registered")
        _REGISTRY[name] = factory
        return factory

    return decorator


def create_equation(name: str, **kwargs) -> Equation:
    try:
        factory = _REGISTRY[name]
    except KeyError as error:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown equation '{name}'. Available: {available}") from error
    return factory(**kwargs)


def available_equations() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))
