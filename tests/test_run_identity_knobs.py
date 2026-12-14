"""A knob added to the run record later must not block resuming an earlier run."""
import json

import pytest

from agent_search.evaluation.identity import _check_run_identity


def _dir(tmp_path, knobs):
    d = tmp_path / "run"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"dataset": "x", "env_knobs": knobs}))
    (d / "rows.jsonl").write_text("{}\n")
    return str(d)


def test_an_unset_new_knob_is_the_same_experiment(tmp_path):
    d = _dir(tmp_path, {"A": 1})
    _check_run_identity(d, {"dataset": "x", "env_knobs": {"A": 1, "NEW": None}})


def test_a_set_new_knob_is_a_different_experiment(tmp_path):
    d = _dir(tmp_path, {"A": 1})
    with pytest.raises(SystemExit):
        _check_run_identity(d, {"dataset": "x", "env_knobs": {"A": 1, "NEW": "on"}})
