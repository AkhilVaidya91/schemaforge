"""schemaforge: prompt-guided, schema-constrained JSON extraction with Qwen3.5-0.8B on CPU."""
__version__ = "0.1.0"

from .prompts import PromptOptions, register_type  # noqa: E402


def __getattr__(name):
    if name in ("SchemaForge", "ExtractResult"):
        from . import core

        return getattr(core, name)
    if name in ("EngineOptions", "Engine"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)


__all__ = ["SchemaForge", "ExtractResult", "EngineOptions", "Engine", "PromptOptions", "register_type", "__version__"]
