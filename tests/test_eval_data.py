import json
from pathlib import Path

GOLD = Path("data/eval/gold.json")
VALID = {"covered", "partial", "missing"}


def test_gold_set_is_consistent():
    gold = json.loads(GOLD.read_text(encoding="utf-8-sig"))
    for path in gold["cvs"].values():
        assert Path(path).exists()
    for req in gold["requirements"]:
        assert req["type"] in {"must", "nice"}
        assert set(req["expected"]) == set(gold["cvs"])      # exactly one label per CV
        assert set(req["expected"].values()) <= VALID
