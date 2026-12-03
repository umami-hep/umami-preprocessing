from __future__ import annotations

import numpy as np
import pytest

from upp.classes.variable_config import VariableConfig


def get_variables():
    return {
        "jets": {"inputs": ["pt"], "labels": ["eta"]},
        "hits": {"inputs": ["a", "b"]},
    }


def get_batch(num_jets=4, num_hits=7):
    jets = np.zeros(num_jets, dtype=[("pt", "f4"), ("eta", "f4")])
    hits = np.zeros((num_jets, num_hits), dtype=[("a", "f4"), ("b", "f4"), ("valid", "?")])
    hits["a"] = np.arange(num_hits)
    return {"jets": jets, "hits": hits}


def test_no_max_constituents():
    vc = VariableConfig(get_variables())
    batch = get_batch()
    assert vc.truncate(batch) is batch
    shapes = {"jets": (4,), "hits": (4, 7)}
    assert vc.truncate_shapes(shapes) is shapes


def test_truncate():
    vc = VariableConfig(get_variables(), max_constituents={"hits": 3})
    batch = get_batch()
    out = vc.truncate(batch)
    assert out["jets"] is batch["jets"]
    assert out["hits"].shape == (4, 3)
    np.testing.assert_array_equal(out["hits"]["a"], batch["hits"]["a"][:, :3])
    # the input batch is not modified
    assert batch["hits"].shape == (4, 7)
    # applying the cut twice changes nothing
    assert vc.truncate(out)["hits"].shape == (4, 3)


def test_truncate_shapes():
    vc = VariableConfig(get_variables(), max_constituents={"hits": 3})
    assert vc.truncate_shapes({"jets": (4,), "hits": (4, 7)}) == {"jets": (4,), "hits": (4, 3)}
    assert vc.truncate_shapes({"jets": (4,), "hits": (4, 3)}) == {"jets": (4,), "hits": (4, 3)}
    with pytest.raises(ValueError, match="only stores 2 per object"):
        vc.truncate_shapes({"jets": (4,), "hits": (4, 2)})


def test_truncate_shapes_skips_other_groups():
    vc = VariableConfig(get_variables(), max_constituents={"hits": 3})
    # groups that are not written, or that have no constituent dimension, are left alone
    assert vc.truncate_shapes({"jets": (4,)}) == {"jets": (4,)}
    assert vc.truncate_shapes({"jets": (4,), "hits": (4,)}) == {"jets": (4,), "hits": (4,)}


def test_max_constituents_kept_by_add_global_vars():
    vc = VariableConfig(get_variables(), max_constituents={"hits": 3})
    assert vc.add_global_vars(["mass"]).max_constituents == {"hits": 3}


@pytest.mark.parametrize("bad", [{"jets": 3}, {"tracks": 3}, {"hits": 0}, {"hits": 2.5}])
def test_invalid_max_constituents(bad):
    with pytest.raises(ValueError, match="max_constituents"):
        VariableConfig(get_variables(), max_constituents=bad)
