"""Test instance binding in isolation. No cryptographic claims."""

from dataclasses import replace
import json
import numpy as np
from zkfaith.protocol import Applicant, Notice, Published, Regulator
from zkfaith.config import load
from zkfaith import zk


def test_instance_checks(tmp_path, monkeypatch):
    policy = Regulator().publish(load(), 1, "c123", "bits", "B0", [3, 4])
    published = Published(policy, (99,), tmp_path, 2, 2)
    (tmp_path / "settings.json").write_text("{}")
    path = tmp_path / "proof.json"
    monkeypatch.setattr(zk, "verify", lambda *_: True)
    monkeypatch.setattr(zk, "encode", lambda args, s: np.concatenate(args).tolist())
    monkeypatch.setattr(zk, "decode", lambda fields, s, n: tuple(fields[-n:]))
    z = (0, 1, 1, 1, 1)
    n = Notice(0, (1, 0), None, z, zk.ProofBundle(path, z, (99,), {}))

    def check(fields, notice=n):
        path.write_text(json.dumps({"instances": [fields]}))
        return Applicant().verify(notice, np.array([5, 6]), published).reason

    fields = [99, 5, 6, 1, 0, 3, 4, *z]
    assert check(fields) == "ok"
    for index, reason in [
        (0, "commitment_mismatch"),
        (2, "instance_mismatch_x"),
        (3, "instance_mismatch_m"),
        (5, "instance_mismatch_b"),
        (9, "instance_mismatch_outputs"),
    ]:
        altered = fields.copy()
        altered[index] += 1
        assert check(altered) == reason
    assert check(fields, replace(n, y=1)) == "instance_mismatch_y"
    assert check(fields, replace(n, m=(1, 1))) == "bad_mask"
    assert (
        check(fields[:-1] + [0], replace(n, outputs=(*z[:-1], 0)))
        == "criterion_failed:c3"
    )
    monkeypatch.setattr(zk, "verify", lambda *_: False)
    assert check(fields) == "proof_invalid"
