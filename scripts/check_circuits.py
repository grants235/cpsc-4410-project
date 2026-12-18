"""Check every held-out row plus 50 validation rows on trained models."""

from itertools import product
from pathlib import Path
import numpy as np
import torch
from zkfaith.circuit import FaithModule, export_onnx, FIELDS
from zkfaith.config import sets
from zkfaith.criteria import reference
from zkfaith.explain import occlusion_effects, honest_reasons
from .common import cases, save


def main():
    folder = Path("artifacts/onnx")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        x = X[np.r_[t, v[:50]]]
        b = B["approved_medoid"]
        for k in c.ks:
            m, _ = honest_reasons(occlusion_effects(model, x, b, G), k)
            r = reference(model, x, b, m, G, c.tau_c, c.tau_s, c.c1_mode)
            for criteria, mode, regime in product(
                sets(), ("slack", "bits"), ("B0", "B1")
            ):
                module = FaithModule(
                    model,
                    G,
                    k,
                    c.tau_c,
                    c.tau_s,
                    c.c1_mode,
                    criteria,
                    c.L,
                    mode,
                    None if regime == "B0" else b,
                )
                session = export_onnx(
                    module, folder / f"{name}_{criteria}_{mode}_{regime}_{k}.onnx"
                )
                expected = np.column_stack(
                    [model(torch.tensor(x)).detach().numpy()]
                    + [r[f].slack for f in FIELDS[criteria]]
                )
                raw = expected.copy()
                if mode == "bits":
                    expected = (expected >= 0).astype(float)
                    expected[:, 0] = r["y"]
                if criteria == "c1234":
                    expected = np.column_stack([expected, r["values"], r["gap"]])
                for j, (a, mask, ref) in enumerate(zip(x, m, expected)):
                    args = module.inputs(a, mask, b)
                    z = module(*args).detach().numpy()
                    ort = session.run(
                        None,
                        {
                            i.name: w.detach().numpy()
                            for i, w in zip(session.get_inputs(), args)
                        },
                    )[0]
                    delta, ort_delta = abs(z - ref), abs(ort - z)
                    near = np.zeros(len(ref), dtype=bool)
                    if mode == "bits":
                        near[: raw.shape[1]] = abs(raw[j]) <= 2**-14
                    invalid = (delta > 1e-5) | (ort_delta > 1e-5)
                    rows.append(
                        dict(
                            boundary=bool((near & invalid).any()),
                            failed=bool(invalid.any()),
                            model=name,
                            k=k,
                            criteria=criteria,
                            mode=mode,
                            regime=regime,
                            split="test" if j < len(t) else "validation",
                            applicant=np.r_[t, v][j],
                            torch_error=np.max(abs(z - ref)),
                            onnx_error=np.max(abs(ort - z)),
                        )
                    )
    save("circuit_checks", rows)
    failed = [r for r in rows if r["failed"]]
    print(len(rows), "comparisons,", len(failed), "outside tolerance")
    if failed:
        raise AssertionError(failed[0])


if __name__ == "__main__":
    main()
