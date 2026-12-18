import numpy as np
import torch
from zkfaith.explain import honest_reasons, occlusion_effects
from zkfaith.criteria import reference, distributional


def check_linear(w):
    model = torch.nn.Linear(len(w), 1, bias=False).double()
    model.weight.data.copy_(torch.tensor(w, dtype=torch.double))
    G = np.eye(len(w))
    x, b = np.zeros(len(w)), np.ones(len(w))
    d = occlusion_effects(model, x, b, G)
    np.testing.assert_array_equal(d, w)
    m, _ = honest_reasons(d, 2)
    r = reference(model, x, b, m, G, c1_mode="flip")
    assert r["c3"].passed and abs(r["gap"]) < 1e-9
    assert r["c1"].passed == (d @ m >= 0)
    if d.max() > d.min():
        m[d.argmax()] = 0
        m[d.argmin()] = 1
        if m.sum() == 2:
            assert not reference(model, x, b, m, G)["c3"].passed


def test_linear():
    check_linear([1, -2, 4, 3])
    model = torch.nn.Linear(3, 1).double()
    model.weight.data.fill_(1)
    model.bias.data.fill_(-2)
    args = model, np.zeros(3), np.array([3.0, 1.0, 0.0]), np.array([1, 0, 0]), np.eye(3)
    r = reference(*args)
    assert [r[k].slack for k in ["c1", "c2", "c3", "positive"]] == [2.5, 1, 2, 3]
    assert distributional(model, args[1], [args[2]] * 2, *args[3:])["c3"].slack == 2


def test_properties():
    try:
        from hypothesis import given, strategies as st
    except ImportError:
        from zkfaith.config import load

        rng = np.random.default_rng(load().seed)
        for _ in range(200):
            check_linear(rng.integers(-100, 101, size=rng.integers(4, 21)))
        return

    @given(st.lists(st.integers(-100, 100), min_size=4, max_size=20))
    def prop(w):
        check_linear(w)

    prop()


def test_identity_resets():
    from zkfaith.config import load
    from zkfaith.models import build

    c = load()
    torch.manual_seed(c.seed)
    model = build(61, 16)
    x = np.random.default_rng(c.seed).normal(size=(7, 61))
    m = np.zeros((7, 61))
    m[:, :4] = 1
    r = reference(model, x, x.copy(), m, np.eye(61))
    assert np.all(r["positive"].slack == 0)
    assert np.all(r["c3"].slack == 0)
    assert np.all(r["values"] == 0)
