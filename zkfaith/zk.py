"""Local prover files stay under artifacts. Only proof.json is sent."""

import asyncio
import inspect
import json
import hashlib
import uuid
import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import numpy as np

try:
    import ezkl
except ModuleNotFoundError:
    ezkl = None
from .bench import Bench
from .circuit import export_onnx


def call(fn, *args):
    async def run():
        result = fn(*(str(x) if isinstance(x, Path) else x for x in args))
        return await result if inspect.isawaitable(result) else result

    return asyncio.run(run())


def read(p):
    return json.loads(p.read_text())


def data(path, rows):
    path.write_text(
        json.dumps(
            {
                "input_data": [
                    np.concatenate([v.numpy().flatten() for v in col]).tolist()
                    for col in zip(*rows)
                ]
            }
        )
    )


def fields(path):
    (instance,) = read(path)["instances"]
    return instance


def encode(args, settings):
    scales = settings["model_input_scales"]
    return [
        ezkl.float_to_felt(float(v), scale)
        for arr, scale in zip(args, scales, strict=True)
        for v in np.asarray(arr, dtype=np.float32).flatten()
    ]


def decode(instance, settings, n):
    (scale,) = settings["model_output_scales"]
    return tuple(ezkl.felt_to_float(f, scale) for f in instance[-n:])


@dataclass(frozen=True)
class ProofBundle:
    path: Path
    outputs: tuple
    commitment: tuple
    timings: dict


def srs_mode():
    value = os.environ.get("ZKFAITH_SRS", "download")
    if value not in ("download", "local-test"):
        raise ValueError("Expected download or local-test")
    return value


def prepare_srs(settings, destination):
    k = read(settings)["run_args"]["logrows"]
    cache = Path("artifacts/srs") / srs_mode() / str(k)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        tmp = cache.with_name(uuid.uuid4().hex)
        if srs_mode() == "local-test":
            call(ezkl.gen_srs, tmp, k)
        else:
            call(ezkl.get_srs, settings, None, tmp)
        try:
            cache.hardlink_to(tmp)
        except FileExistsError:
            pass
        tmp.unlink()
    if not destination.exists():
        destination.hardlink_to(cache)


def setup(module, name, regime, calibration, target="accuracy", fresh=False):
    if ezkl is None:
        raise RuntimeError(
            "EZKL unavailable. Install the pinned dependencies with make install."
        )
    root = Path("artifacts/keys") / f"{name}_{module.criteria}_{regime}"
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (uuid.uuid4().hex + ".onnx")
    export_onnx(module, tmp, fixed_point=True)
    key = hashlib.sha256(
        tmp.read_bytes()
        + str((module.k, target, version("ezkl"), srs_mode(), "v2")).encode()
    ).hexdigest()
    p = root / key
    if fresh:
        p = p / "benchmark"
    p.mkdir(parents=True, exist_ok=True)
    tmp.replace(p / "model.onnx")
    bench = Bench()
    if not (p / "compiled").exists() and not (p / "ready").exists():
        (p / "ready").unlink(missing_ok=True)
        data(p / "cal.json", calibration[:: max(1, len(calibration) // 8)][:8])
        args = ezkl.PyRunArgs()
        args.input_visibility = args.output_visibility = "public"
        args.param_visibility = "hashed"
        for t in ("resources", "accuracy"):
            path = p / f"{t}.json"
            bench.run(
                "settings_" + t, call, ezkl.gen_settings, p / "model.onnx", path, args
            )
            bench.run(
                "calibrate_" + t,
                call,
                ezkl.calibrate_settings,
                p / "cal.json",
                p / "model.onnx",
                path,
                t,
                2.0,
                [10 if t == "resources" else 14],
                [1],
            )
        s = p / "settings.json"
        s.write_bytes((p / f"{target}.json").read_bytes())
        bench.run(
            "compile", call, ezkl.compile_circuit, p / "model.onnx", p / "network", s
        )
        bench.run("srs", prepare_srs, s, p / "srs")
        (p / "compiled").touch()
    if fresh or not (p / "ready").exists():
        bench.run(
            "setup", call, ezkl.setup, p / "network", p / "vk", p / "pk", p / "srs"
        )
        (p / "ready").touch()
    return p, bench


def witness(p, args, bench):
    folder = Path("artifacts/proofs") / uuid.uuid4().hex
    folder.mkdir(parents=True)
    data(folder / "input.json", [args])
    bench.run(
        "witness",
        call,
        ezkl.gen_witness,
        folder / "input.json",
        p / "network",
        folder / "witness.json",
    )
    return folder


def commitment(folder):
    hashes = read(folder / "witness.json")["processed_params"]["poseidon_hash"]
    if not hashes:
        raise ValueError("Missing parameter hash")
    return tuple(hashes)


def verify(path, p):
    return call(ezkl.verify, path, p / "settings.json", p / "vk", p / "srs")


def prove(p, args, n):
    bench = Bench()
    folder = witness(p, args, bench)
    path = folder / "proof.json"
    bench.run(
        "prove",
        call,
        ezkl.prove,
        folder / "witness.json",
        p / "network",
        p / "pk",
        path,
        p / "srs",
    )
    if not bench.run("verify", verify, path, p):
        raise ValueError("Local verification failed")
    s = read(p / "settings.json")
    instance = fields(path)
    com = commitment(folder)
    inputs = encode(args, s)
    if instance[:-n] != list(com) + inputs:
        raise ValueError("Unexpected EZKL instance layout")
    bench.update(
        proof_bytes=path.stat().st_size,
        ezkl=version("ezkl"),
        srs_mode=srs_mode(),
        settings=str(p / "settings.json"),
        logrows=s["run_args"]["logrows"],
        rows=s.get("num_rows", s.get("num_constraints")),
    )
    (folder / "metrics.json").write_text(json.dumps(bench))
    return ProofBundle(path, decode(instance, s, n), com, bench)
