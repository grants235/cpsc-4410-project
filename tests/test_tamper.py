import pytest


@pytest.mark.slow
@pytest.mark.zk
def test_tamper():
    from scripts.common import cases
    from zkfaith.protocol import Lender, Regulator, Applicant
    from zkfaith.attacks import swapped_lenders, tamper

    c, name, model, X, groups, G, B, tr, v, t, ids = next(cases())
    b = B["approved_medoid"]
    for regime in ("B0", "B1"):
        lender = Lender(
            name, model, G, b, Regulator().publish(c, c.k, "c123", "bits", regime, b)
        )
        pub = lender.setup(X[v])
        x, other = X[ids[:2]]
        for kind, n, subject, want in tamper(
            lender, x, other, lender.respond(x), swapped_lenders(lender)
        ):
            assert Applicant().verify(n, subject, pub).reason == want, kind
