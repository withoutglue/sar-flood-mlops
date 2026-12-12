from types import SimpleNamespace

import pytest

from sarflood.registry import promote_challenger, roll_back_champion, rolled_back_versions

MODEL = "workspace.sarflood_dev.water_mask"


class FakeRegistry:
    """The MlflowClient calls the alias swaps use, over in-memory aliases and version tags."""

    def __init__(self, aliases: dict[str, str], versions: tuple[str, ...] = ()) -> None:
        self.aliases = dict(aliases)
        self.versions = set(versions) | set(aliases.values())
        self.version_tags: dict[str, dict[str, str]] = {}

    def get_registered_model(self, name: str) -> SimpleNamespace:
        assert name == MODEL
        return SimpleNamespace(aliases=dict(self.aliases))

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        assert name == MODEL
        self.aliases[alias] = version

    def delete_registered_model_alias(self, name: str, alias: str) -> None:
        assert name == MODEL
        del self.aliases[alias]

    def set_model_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        assert name == MODEL
        self.version_tags.setdefault(version, {})[key] = value

    def search_model_versions(self, filter_string: str) -> list[SimpleNamespace]:
        assert filter_string == f"name='{MODEL}'"
        return [SimpleNamespace(version=version) for version in sorted(self.versions)]

    def get_model_version(self, name: str, version: str) -> SimpleNamespace:
        assert name == MODEL
        return SimpleNamespace(version=version, tags=dict(self.version_tags.get(version, {})))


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


class TestRollBackChampion:
    def test_previous_champion_becomes_champion(self):
        registry = FakeRegistry({"champion": "3", "previous_champion": "1"})
        rollback = roll_back_champion(registry, MODEL)
        assert registry.aliases["champion"] == "1"
        assert (rollback.rolled_back, rollback.restored) == ("3", "1")

    def test_refuses_when_there_is_no_previous_champion(self):
        registry = FakeRegistry({"champion": "3"})
        with pytest.raises(ValueError, match="previous_champion"):
            roll_back_champion(registry, MODEL)
        assert registry.aliases == {"champion": "3"}

    def test_a_second_rollback_refuses_instead_of_rolling_forward(self):
        registry = FakeRegistry({"champion": "3", "previous_champion": "1"})
        roll_back_champion(registry, MODEL)
        with pytest.raises(ValueError, match="previous_champion"):
            roll_back_champion(registry, MODEL)
        assert registry.aliases == {"champion": "1"}

    def test_rolled_back_version_is_found_for_the_rerun(self):
        registry = FakeRegistry({"champion": "3", "previous_champion": "1"}, versions=("2",))
        roll_back_champion(registry, MODEL)
        assert rolled_back_versions(registry, MODEL) == {"3"}

    def test_finishes_a_rollback_that_stopped_before_deleting_previous_champion(self):
        registry = FakeRegistry({"champion": "1", "previous_champion": "1"}, versions=("3",))
        registry.version_tags["3"] = {"rolled_back_to": "1"}
        rollback = roll_back_champion(registry, MODEL)
        assert (rollback.rolled_back, rollback.restored) == ("3", "1")
        assert registry.aliases == {"champion": "1"}

    def test_refuses_when_previous_champion_is_champion_without_a_rolled_back_version(self):
        registry = FakeRegistry({"champion": "1", "previous_champion": "1"})
        with pytest.raises(ValueError, match="already"):
            roll_back_champion(registry, MODEL)
        assert registry.aliases == {"champion": "1", "previous_champion": "1"}

    def test_refuses_when_there_is_no_champion(self):
        registry = FakeRegistry({"previous_champion": "1"})
        with pytest.raises(ValueError, match="no @champion"):
            roll_back_champion(registry, MODEL)
        assert registry.aliases == {"previous_champion": "1"}
