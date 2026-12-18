import pytest


@pytest.mark.slow
@pytest.mark.zk
def test_flow():
    from scripts.common import cases
    from zkfaith.protocol import Lender, Regulator, Applicant

    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        if name == "MLP_M":
            continue
        b = B["approved_medoid"]
        for regime in ("B0", "B1"):
            policy = Regulator().publish(c, c.k, "c123", "bits", regime, b)
            lender = Lender(name, model, G, b, policy)
            pub = lender.setup(X[v])
            for x in X[ids[:3]]:
                n = lender.respond(x)
                result = Applicant().verify(n, x, pub)
                assert result.ok == bool(n.y or all(n.outputs[1:]))
                assert result.ok or result.reason.startswith("criterion_failed:")
