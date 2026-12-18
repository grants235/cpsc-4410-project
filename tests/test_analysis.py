import pandas as pd
import pytest
from scripts.run_e4_tamper import agreement_summary
from scripts.analysis import compare
from zkfaith import zk


def test_joint_agreement():
    bits = pd.DataFrame(
        dict(
            model=["M"] * 10,
            regime=["B0"] * 10,
            applicant=[1] * 5 + [2] * 5,
            match=[True] * 9 + [False],
        )
    )
    row = agreement_summary(bits).iloc[0]
    assert row.agreement == 0.5 and row.applicants == 2


def test_match():
    frame = pd.DataFrame(
        dict(
            applicant=[1] * 3,
            k=[2] * 3,
            model=["A", "A", "B"],
            baseline=["a", "b", "b"],
            reasons=["1 2", "1 3", "1 3"],
            c1=[True, False, False],
            c2=True,
            c3=True,
        )
    )
    r = compare(frame).set_index("change")
    assert r.loc["baseline", "jaccard"] == pytest.approx(1 / 3)
    assert r.loc["model", "jaccard"] == 1


def test_sync_async():
    async def f(x):
        return x

    assert zk.call(f, 5) == zk.call(int, "5")
