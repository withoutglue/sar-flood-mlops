from types import SimpleNamespace

import pytest

from sarflood.registry import promote_challenger

MODEL = "workspace.sarflood_dev.water_mask"


class FakeRegistry:
    """The two MlflowClient calls the alias swap uses, over an in-memory alias map."""

    def __init__(self, aliases: dict[str, str]) -> None:
        self.aliases = dict(aliases)

    def get_registered_model(self, name: str) -> SimpleNamespace:
        assert name == MODEL
        return SimpleNamespace(aliases=dict(self.aliases))

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        assert name == MODEL
        self.aliases[alias] = version


class TestPromoteChallenger:
    def test_old_champion_becomes_previous_champion(self):
        registry = FakeRegistry({"champion": "1", "challenger": "3", "previous_champion": "0"})
        promote_challenger(registry, MODEL, "3", scored_champion="1")
        assert registry.aliases["champion"] == "3"
        assert registry.aliases["previous_champion"] == "1"

    def test_refuses_when_the_challenger_is_already_champion(self):
        registry = FakeRegistry({"champion": "3", "previous_champion": "1"})
        with pytest.raises(ValueError, match="already"):
            promote_challenger(registry, MODEL, "3", scored_champion="3")
        assert registry.aliases == {"champion": "3", "previous_champion": "1"}

    def test_refuses_when_there_is_no_champion(self):
        registry = FakeRegistry({})
        with pytest.raises(ValueError, match="champion"):
            promote_challenger(registry, MODEL, "3", scored_champion="1")
        assert registry.aliases == {}

    def test_refuses_when_the_champion_moved_after_the_gate_scored_it(self):
        registry = FakeRegistry({"champion": "2", "previous_champion": "1"})
        with pytest.raises(ValueError, match="v2"):
            promote_challenger(registry, MODEL, "3", scored_champion="1")
        assert registry.aliases == {"champion": "2", "previous_champion": "1"}
