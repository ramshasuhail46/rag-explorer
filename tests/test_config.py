"""Tests for config.py."""
import pytest

from rag_explorer.config import RAGConfig


def test_default_config_is_valid():
    config = RAGConfig()
    assert config.chunker == "fixed"
    assert config.k == 5


@pytest.mark.parametrize(
    "settings",
    [
        {"chunker": "magic"},
        {"chunk_size": 0},
        {"overlap": -1},
        {"chunk_size": 100, "overlap": 100},
        {"k": 0},
        {"k": 51},
    ],
)
def test_invalid_settings_raise(settings):
    with pytest.raises(ValueError):
        RAGConfig(**settings)


def test_config_cannot_be_changed_after_creation():
    config = RAGConfig()
    with pytest.raises(AttributeError):
        config.k = 10
