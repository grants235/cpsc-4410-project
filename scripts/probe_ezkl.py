"""Small compatibility probe independent of OpenML."""

import inspect
import json
from pathlib import Path
from importlib.metadata import version
import torch
import numpy as np
import ezkl
from zkfaith.circuit import export_onnx, FaithModule
from zkfaith.config import load
from zkfaith.zk import call


def main():
    torch.manual_seed(load().seed)
    p = Path("artifacts/probe")
    p.mkdir(parents=True, exist_ok=True)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1)
    )
    module = FaithModule(
        model, np.eye(4), 2, 0.5, 0, "margin", "c123", 128, "bits", np.ones(4)
    )
    export_onnx(module, p / "toy.onnx", fixed_point=True)
    result = {"ezkl": version("ezkl")}
    for name in ("calibrate_settings", "get_srs", "gen_witness"):
        result[name] = str(inspect.signature(getattr(ezkl, name)))
    for visibility in ("hashed", "polycommit"):
        try:
            args = ezkl.PyRunArgs()
            args.input_visibility = args.output_visibility = "public"
            args.param_visibility = visibility
            path = p / f"{visibility}.json"
            call(ezkl.gen_settings, p / "toy.onnx", path, args)
            call(ezkl.compile_circuit, p / "toy.onnx", p / visibility, path)
            result[visibility] = "compiled"
        except Exception as err:
            result[visibility] = str(err)
    (p / "probe.json").write_text(json.dumps(result, indent=2))
    print(result)
    if result["hashed"] != "compiled":
        raise RuntimeError("Hashed comparison/reduction probe failed")


if __name__ == "__main__":
    main()
