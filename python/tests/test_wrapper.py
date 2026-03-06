import pytest
from pypysr import PySRRegressor


def test_init_with_dict_positional():
    options = {"niterations": 5, "maxsize": 10, "custom_option": "abc"}
    m = PySRRegressor(options)
    assert m.niterations == 5
    assert m.maxsize == 10
    # the extra key should be kept for later forwarding
    assert "custom_option" in m.kwargs and m.kwargs["custom_option"] == "abc"


def test_init_with_kwargs():
    options = {"niterations": 7, "maxsize": 15}
    m = PySRRegressor(**options)
    assert m.niterations == 7
    assert m.maxsize == 15
    assert m.kwargs == {}


def test_init_merges_both():
    # positional dict and keyword args should merge, keywords win
    m = PySRRegressor({"niterations": 1, "maxsize": 3}, niterations=9)
    assert m.niterations == 9
    assert m.maxsize == 3


def test_template_spec_exists():
    # ensure the wrapper class is importable and can be constructed with simple args
    from pypysr import TemplateExpressionSpec, TemplateStructure
    struct = TemplateStructure()  # default empty structure
    spec = TemplateExpressionSpec(structure=struct)
    # the underlying Julia object should exist
    assert hasattr(spec, '_jl')
    assert hasattr(struct, '_jl')
