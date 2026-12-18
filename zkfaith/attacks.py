import numpy as np
from sklearn.linear_model import Ridge
from .explain import score, occlusion_effects, honest_reasons, reset


def candidates(model, train, groups, n, seed):
    rng = np.random.default_rng(seed)
    approved = train[score(model, train) >= 0]
    count = (n - len(train)) // 2
    mid = approved[rng.integers(len(approved), size=(2, count))].mean(0)
    mixed = np.empty((n - count - len(train), train.shape[1]), dtype=train.dtype)
    for _, j in groups:
        mixed[:, j] = train[rng.integers(len(train), size=len(mixed))][:, j]
    return np.vstack([train, mid, mixed])


def evaluate(model, x, b, G, k, c):
    d = occlusion_effects(model, x, b, G)
    m, tie = honest_reasons(d, k)
    r = score(model, reset(x, b, m, G))
    c1 = r >= 0 if c.c1_mode == "flip" else r - score(model, x) >= c.tau_c
    c2 = score(model, reset(x, b, 1 - m, G)) <= -c.tau_s
    c3 = np.where(m, d, np.inf).min(-1) >= 0
    return d, m, tie, np.stack([c1, c2, c3], axis=-1)


def adversarial_baseline(model, x, pool, mean, G, k, c, targets):
    # Each row contains all candidate outcomes for one applicant.
    _, base, _, required = evaluate(model, x, mean, G, k, c)
    rows = [evaluate(model, a, pool, G, k, c) for a in x]
    masks = np.stack([row[1] for row in rows])
    passed = np.stack([row[3] for row in rows])
    feasible = (passed.sum(0) >= required.sum(0)).all(-1)
    for target in targets:
        present = masks[:, :, target].astype(bool)
        successful = ~present & passed.all(-1)
        affected = base[:, target].astype(bool)
        chosen = np.where(
            (successful.any(1) & affected)[:, None], pool[successful.argmax(1)], mean
        )
        yield target, "B2", chosen, True
        idx = np.where(feasible, present.sum(0), np.inf).argmin()
        yield target, "B1", pool[idx] if feasible.any() else mean, bool(feasible.any())


def query_extraction(oracle, applicants, baseline, G, masks):
    points = np.concatenate(
        [
            np.stack(
                [
                    x,
                    reset(x, baseline, m, G),
                    reset(x, baseline, 1 - m, G),
                    *(x * (1 - G) + baseline * G),
                ]
            )
            for x, m in zip(applicants, masks)
        ]
    )
    return points, oracle(points)


def recover_linear(points, scores):
    design = np.column_stack([points.astype(float), np.ones(len(points))])
    w, _, rank, _ = np.linalg.lstsq(design, scores, rcond=None)
    return w, rank


def output_extraction(notices, mode):
    # A scalar logit constraint for each disclosed reset score.
    points, labels = [], []
    for x, b, G, m, s, c1, c2, values, policy in notices:
        points.append(x)
        labels.append((1.0 if s >= 0 else -1.0) if mode == "ids_bits" else s)
        if mode == "ids_bits":
            # A margin bit alone cannot identify the sign of the reset score.
            if policy.c1_mode == "flip":
                points.append(reset(x, b, m, G))
                labels.append(1 if c1 >= 0 else -1)
            if policy.tau_s == 0:
                points.append(reset(x, b, 1 - m, G))
                labels.append(-1 if c2 >= 0 else 1)
        else:
            points.extend([reset(x, b, m, G), reset(x, b, 1 - m, G)])
            labels.extend(
                [
                    c1 if policy.c1_mode == "flip" else s + c1 + policy.tau_c,
                    -c2 - policy.tau_s,
                ]
            )
            if mode == "values_slack":
                for j in np.flatnonzero(m):
                    points.append(x * (1 - G[j]) + b * G[j])
                    labels.append(s + values[j])
    return np.array(points), np.array(labels)


def surrogate(points, scores, linear, seed):
    from sklearn.neural_network import MLPRegressor

    estimator = (
        Ridge(alpha=0.01)
        if linear
        else MLPRegressor((32, 32), random_state=seed, max_iter=400)
    )
    return estimator.fit(points, scores)


def tamper(lender, x, other, notice, swaps):
    from dataclasses import replace
    import json
    from . import zk

    m = np.array(notice.m)
    d = occlusion_effects(lender.model, x, lender.b, lender.G)
    fake = honest_reasons(-d, lender.policy.k)[0]
    yield "fake_reasons", lender.respond(x, fake), x, "criterion_failed:c3"
    yield "mask_edit", replace(notice, m=tuple(fake)), x, "instance_mismatch_m"
    yield "wrong_decision", replace(notice, y=1 - notice.y), x, "instance_mismatch_y"
    yield "replay", notice, other, "instance_mismatch_x"
    yield "bad_count", replace(notice, m=tuple(m * 0)), x, "bad_mask"
    yield "nonbinary", replace(notice, m=tuple(m * 0.5)), x, "bad_mask"
    for attack, expected in (
        ("model_swap", "commitment_mismatch"),
        (
            "baseline_swap",
            "instance_mismatch_b"
            if lender.policy.regime == "B0"
            else "commitment_mismatch",
        ),
    ):
        yield attack, swaps[attack].respond(x, m), x, expected
    for attack in ("corruption", "instance_edit"):
        raw = zk.read(notice.proof.path)
        if attack == "corruption":
            proof = raw["proof"]
            if isinstance(proof, str):
                raw["proof"] = proof[:-2] + f"{int(proof[-2:], 16) ^ 1:02x}"
            else:
                proof[-1] ^= 1
        else:
            arr = raw["instances"][0]
            arr[-1] = (
                zk.ezkl.float_to_felt(0.0, 0)
                if arr[-1] != zk.ezkl.float_to_felt(0.0, 0)
                else zk.ezkl.float_to_felt(1.0, 0)
            )
        path = notice.proof.path.with_name(attack + ".json")
        path.write_text(json.dumps(raw))
        yield (
            attack,
            replace(notice, proof=replace(notice.proof, path=path)),
            x,
            "proof_invalid",
        )


def swapped_lenders(lender):
    from copy import deepcopy
    from dataclasses import replace
    import torch
    from . import zk
    from .circuit import export_onnx
    from .protocol import Lender

    result = {}
    for attack in ("model_swap", "baseline_swap"):
        model, b = deepcopy(lender.model), lender.b.copy()
        if attack == "model_swap":
            with torch.no_grad():
                next(model.parameters()).flatten()[0].add_(0.125)
        else:
            b[0] += 0.25
        alt = Lender(lender.name, model, lender.G, b, lender.policy)
        pub = lender.published
        if attack == "model_swap" or lender.policy.regime == "B1":
            # Use precisely the original settings, SRS and keys.
            p = pub.directory / attack
            p.mkdir(exist_ok=True)
            for file in ("settings.json", "srs", "pk", "vk"):
                dest = p / file
                if not dest.exists():
                    dest.hardlink_to(pub.directory / file)
            export_onnx(alt.module, p / "model.onnx", fixed_point=True)
            zk.call(
                zk.ezkl.compile_circuit,
                p / "model.onnx",
                p / "network",
                p / "settings.json",
            )
            pub = replace(pub, directory=p)
        alt.published = pub
        result[attack] = alt
    return result
