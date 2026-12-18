from itertools import product
import pytest
import numpy as np
import torch
from zkfaith.circuit import FaithModule, export_onnx, FIELDS
from zkfaith.config import load, sets
from zkfaith.models import build
from zkfaith.explain import honest_reasons, occlusion_effects
from zkfaith.criteria import reference


@pytest.mark.onnx
@torch.no_grad()
def test_grid(sample, tmp_path):
    X, _, _, G, tr, v, t = sample
    x = X[np.r_[t, v[:50]]]
    b = X[tr].mean(0)
    c = load()
    for width in c.models.values():
        model = build(X.shape[1], width)
        m, _ = honest_reasons(occlusion_effects(model, x, b, G), c.k)
        r = reference(model, x, b, m, G)
        for criteria, mode, public in product(sets(), ("bits", "slack"), (True, False)):
            mod = FaithModule(
                model,
                G,
                c.k,
                c.tau_c,
                c.tau_s,
                c.c1_mode,
                criteria,
                c.L,
                mode,
                None if public else b,
            )
            session = export_onnx(mod, tmp_path / "model.onnx")
            expected = np.column_stack(
                [model(torch.tensor(x)).numpy()]
                + [r[f].slack for f in FIELDS[criteria]]
            )
            if mode == "bits":
                expected = (expected >= 0).astype(float)
            if criteria == "c1234":
                expected = np.column_stack([expected, r["values"], r["gap"]])
            for a, mask, ref in zip(x, m, expected):
                args = mod.inputs(a, mask, b)
                out = mod(*args).numpy()
                np.testing.assert_allclose(out, ref, atol=1e-5, rtol=0)
                actual = session.run(
                    None,
                    {i.name: v.numpy() for i, v in zip(session.get_inputs(), args)},
                )[0]
                np.testing.assert_allclose(actual, out, atol=1e-5, rtol=0)


@pytest.mark.onnx
@pytest.mark.parametrize("public", [False, True])
def test_identity_and_tiny_change(tmp_path, public):
    # A negative effect smaller than 1e-7 must still fail both inequalities.
    model = torch.nn.Linear(20, 1, bias=False)
    model.weight.data.fill_(1)
    b = np.zeros(20, dtype=np.float32)
    m = np.eye(20, dtype=np.float32)[-1]
    mod = FaithModule(
        model,
        np.eye(20),
        1,
        0.5,
        0,
        "margin",
        "c123",
        128,
        "bits",
        None if public else b,
    )
    session = export_onnx(mod, tmp_path / "identity.onnx")
    for change, expected in [(0.0, 1.0), (2**-25, 0.0)]:
        args = mod.inputs(m * change, m, b)
        torch_out = mod(*args).detach().numpy()
        out = session.run(
            None, {i.name: a.numpy() for i, a in zip(session.get_inputs(), args)}
        )[0]
        np.testing.assert_array_equal(torch_out[-2:], [expected, expected])
        np.testing.assert_array_equal(out, torch_out)
