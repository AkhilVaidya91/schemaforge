import os

import pytest

MODEL = os.environ.get("SCHEMAFORGE_MODEL", "Qwen/Qwen3.5-0.8B")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SCHEMAFORGE_SKIP_MODEL") == "1":
        skip = pytest.mark.skip(reason="SCHEMAFORGE_SKIP_MODEL=1")
        for it in items:
            if "model" in it.keywords:
                it.add_marker(skip)


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="session")
def vocab(tokenizer):
    from schemaforge.constrain.vocab import load_or_build_vocab

    return load_or_build_vocab(tokenizer, 248320)


@pytest.fixture(scope="session")
def lm():
    from schemaforge.model import load_model

    return load_model(MODEL)


@pytest.fixture(scope="session")
def engine(lm):
    from schemaforge.engine import Engine

    return Engine(lm)
