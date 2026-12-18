from tempfile import TemporaryDirectory
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from . import zk
from .bench import Bench
from .circuit import FaithModule, FIELDS
from .explain import honest_reasons, occlusion_effects


@dataclass(frozen=True)
class Policy:
    criteria: str
    k: int
    tau_c: float
    tau_s: float
    c1_mode: str
    mode: str
    regime: str
    baseline: tuple | None
    L: float


class Regulator:
    def publish(self, c, k, criteria, mode, regime, baseline):
        if regime not in ("B0", "B1"):
            raise ValueError("B2 has no proof protocol")
        return Policy(
            criteria,
            k,
            c.tau_c,
            c.tau_s,
            c.c1_mode,
            mode,
            regime,
            tuple(baseline) if regime == "B0" else None,
            c.L,
        )


@dataclass(frozen=True)
class Published:
    policy: Policy
    commitment: tuple
    directory: Path
    attributes: int
    dimensions: int

    @property
    def vk(self):
        return self.directory / "vk"

    @property
    def count(self):
        return (
            1
            + len(FIELDS[self.policy.criteria])
            + (self.attributes + 1 if self.policy.criteria == "c1234" else 0)
        )


@dataclass(frozen=True)
class Notice:
    y: int
    m: tuple
    values: tuple | None
    outputs: tuple
    proof: zk.ProofBundle


@dataclass(frozen=True)
class VerifyResult:
    reason: str

    @property
    def ok(self):
        return self.reason == "ok"


class Lender:
    def __init__(self, name, model, G, baseline, policy):
        self.name, self.model, self.G, self.b, self.policy = (
            name,
            model,
            G,
            baseline,
            policy,
        )
        p = policy
        self.module = FaithModule(
            model,
            G,
            p.k,
            p.tau_c,
            p.tau_s,
            p.c1_mode,
            p.criteria,
            p.L,
            p.mode,
            baseline if p.regime == "B1" else None,
        )

    def mask(self, x):
        return honest_reasons(
            occlusion_effects(self.model, x, self.b, self.G), self.policy.k
        )[0]

    def setup(self, validation, fresh=False):
        args = [self.module.inputs(x, self.mask(x), self.b) for x in validation]
        path, self.bench = zk.setup(
            self.module, self.name, self.policy.regime, args, fresh=fresh
        )
        com = zk.commitment(zk.witness(path, args[0], Bench()))
        self.published = Published(self.policy, com, path, *self.G.shape)
        return self.published

    def respond(self, x, m=None):
        if m is None:
            m = self.mask(x)
        p = self.published
        bundle = zk.prove(p.directory, self.module.inputs(x, m, self.b), p.count)
        z = bundle.outputs
        values = z[5:-1] if self.policy.criteria == "c1234" else None
        return Notice(
            int(z[0] >= 0 if self.policy.mode == "slack" else z[0]),
            tuple(m),
            values,
            z,
            bundle,
        )


class Applicant:
    def verify(self, notice, x, published):
        p = published
        rule = p.policy
        m = notice.m
        if (
            len(m) != p.attributes
            or any(v not in (0, 1) for v in m)
            or sum(m) != rule.k
        ):
            return VerifyResult("bad_mask")
        if np.shape(x) != (p.dimensions,) or not np.isfinite(x).all():
            return VerifyResult("instance_mismatch_x")
        try:
            # Verify and parse the same private snapshot of the received file.
            with TemporaryDirectory() as folder:
                path = Path(folder) / "notice.json"
                path.write_bytes(notice.proof.path.read_bytes())
                if not zk.verify(path, p.directory):
                    return VerifyResult("proof_invalid")
                fields = zk.fields(path)
            settings = zk.read(p.directory / "settings.json")
            z = zk.decode(fields, settings, p.count)
            args, labels = [x], ["x"]
            if rule.criteria != "inference":
                args.append(m)
                labels.append("m")
                if rule.regime == "B0":
                    args.append(rule.baseline)
                    labels.append("b")
            expected = zk.encode(args, settings)
        except Exception:
            return VerifyResult("proof_invalid")
        n = len(p.commitment)
        if tuple(fields[:n]) != p.commitment:
            return VerifyResult("commitment_mismatch")
        if len(fields) != n + len(expected) + p.count:
            return VerifyResult("proof_invalid")
        i = 0
        for a, label in zip(args, labels):
            if fields[n + i : n + i + len(a)] != expected[i : i + len(a)]:
                return VerifyResult("instance_mismatch_" + label)
            i += len(a)
        if (
            not np.isfinite(z).all()
            or z != notice.outputs
            or notice.values != (z[5:-1] if rule.criteria == "c1234" else None)
        ):
            return VerifyResult("instance_mismatch_outputs")
        checks = z[: 1 + len(FIELDS[rule.criteria])]
        if rule.mode == "bits" and any(v not in (0, 1) for v in checks):
            return VerifyResult("proof_invalid")
        bits = [v >= 0 if rule.mode == "slack" else bool(v) for v in checks]
        if notice.y != bits[0]:
            return VerifyResult("instance_mismatch_y")
        if not notice.y:
            for name, passed in reversed(list(zip(FIELDS[rule.criteria], bits[1:]))):
                if not passed:
                    return VerifyResult(
                        "criterion_failed:" + ("c3" if name == "positive" else name)
                    )
        return VerifyResult("ok")
