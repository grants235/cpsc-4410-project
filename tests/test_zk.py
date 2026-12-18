import pytest
import numpy as np

pytestmark = [pytest.mark.slow, pytest.mark.zk]


def test_toy(sample):
    from zkfaith.protocol import Lender, Regulator, Applicant
    from zkfaith.models import build
    from zkfaith.config import load

    c = load()
    b = np.zeros(4, np.float32)
    p = Regulator().publish(c, 2, "c123", "bits", "B1", b)
    lender = Lender("toy", build(4, 4), np.eye(4, dtype=np.float32), b, p)
    X = sample[0][:10, :4]
    pub = lender.setup(X)
    n = lender.respond(X[0])
    assert Applicant().verify(n, X[0], pub).reason.split(":")[0] in (
        "ok",
        "criterion_failed",
    )


def test_twenty():
    from scripts.common import cases
    from zkfaith.protocol import Lender, Regulator

    c, name, model, X, groups, G, B, tr, v, t, ids = next(cases())
    b = B["mean"]
    lender = Lender(
        name, model, G, b, Regulator().publish(c, c.k, "c123", "slack", "B1", b)
    )
    lender.setup(X[v])
    print("quantization tolerance", c.tolerance)
    for a in ids[:20]:
        notice = lender.respond(X[a])
        ref = lender.module(*lender.module.inputs(X[a], notice.m, b)).detach().numpy()
        np.testing.assert_allclose(notice.outputs, ref, atol=c.tolerance, rtol=0)
