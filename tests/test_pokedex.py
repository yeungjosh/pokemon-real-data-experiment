"""Unit tests for Pokedex / Pokemon (run from repo root: pytest)."""

import json

import pytest

from src.data.pokedex import Pokedex, Pokemon


def _entry(name, types, spe, learnset):
    return {
        "name": name,
        "types": types,
        "baseStats": {"hp": 50, "atk": 50, "def": 50, "spa": 50, "spd": 50, "spe": spe},
        "learnset": learnset,
    }


@pytest.fixture
def dex(tmp_path):
    path = tmp_path / "dex.json"
    path.write_text(
        json.dumps(
            [
                _entry("Alpha", ["Fire"], 100, ["Flamethrower", "Protect"]),
                _entry("Beta", ["Water", "Ground"], 40, ["Earthquake", "Protect"]),
            ]
        )
    )
    return Pokedex(path)


def test_pokemon_speed_and_can_learn():
    mon = Pokemon("X", ["Fire"], {"spe": 77}, ["Ember"])
    assert mon.speed == 77
    assert mon.can_learn("Ember")
    assert not mon.can_learn("Surf")
    assert mon.sprite == ""


def test_get_exists_and_all_names(dex):
    assert dex.get("Alpha").types == ["Fire"]
    assert dex.get("Missing") is None
    assert dex.exists("Beta") and not dex.exists("Missing")
    assert dex.all_names() == ["Alpha", "Beta"]


def test_sprite_defaults_to_empty_string(dex):
    assert dex.get("Alpha").sprite == ""


def test_filter_by_type_matches_either_type(dex):
    assert [m.name for m in dex.filter_by_type("Ground")] == ["Beta"]
    assert dex.filter_by_type("Dragon") == []


def test_filter_by_move(dex):
    assert {m.name for m in dex.filter_by_move("Protect")} == {"Alpha", "Beta"}
    assert [m.name for m in dex.filter_by_move("Earthquake")] == ["Beta"]


def test_default_path_loads_shipped_pokedex():
    dex = Pokedex()
    assert len(dex.all_names()) > 0
    first = dex.get(dex.all_names()[0])
    assert first.types and first.speed > 0
