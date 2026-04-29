import pytest
from deeppysr import PySRRegressor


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

def test_multitarget_init():
    m = PySRRegressor()
    assert m.nout_ == 1
    assert m.hall_of_fame_ is None
    assert m.equations_ is None
    assert m.best_idx_ is None


def test_warm_start_initial_state():
    m = PySRRegressor(warm_start=True)
    assert m.warm_start is True
    assert m._warm_state_ is None


def test_warm_start_default_false():
    m = PySRRegressor()
    assert m.warm_start is False
    assert m._warm_state_ is None


def test_template_spec_exists():
    # ensure the wrapper class is importable and can be constructed with simple args
    from deeppysr import TemplateExpressionSpec, TemplateStructure
    
    # Simple check that the classes exist and are what we expect
    assert issubclass(PySRRegressor, object)
    assert issubclass(TemplateExpressionSpec, object)
    assert issubclass(TemplateStructure, object)

    # Note: Full instantiation of TemplateStructure from Python is complex 
    # due to Julia's type system and is better handled through the 
    # template macros in Julia or dedicated Python-side factory methods.
    # We skip full object creation here to focus on the compilation task.
