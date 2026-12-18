import numpy as np
import torch
from torch import nn

FIELDS = {"inference": (), "c12": ("c1", "c2"), "c123": ("c1", "c2", "c3", "positive")}
FIELDS["c1234"] = FIELDS["c123"]


class FaithModule(nn.Module):
    def __init__(
        self, model, G, k, tau_c, tau_s, c1_mode, criteria, L, output_mode, baseline
    ):
        super().__init__()
        if (
            criteria not in FIELDS
            or output_mode not in ("bits", "slack")
            or not 0 < k < len(G)
        ):
            raise ValueError("Invalid circuit")
        self.model, self.k, self.criteria = model, k, criteria
        self.tau_c, self.tau_s, self.c1_mode, self.L = tau_c, tau_s, c1_mode, L
        self.output_mode = output_mode
        self.stable_gap = True
        self.fixed_point = False
        self.register_buffer("G", torch.as_tensor(G, dtype=torch.float32))
        self.register_buffer(
            "baseline",
            None
            if baseline is None
            else torch.as_tensor(baseline, dtype=torch.float32),
        )

    def forward(self, x, m=None, b=None):
        if self.criteria == "inference":
            s = self.model(x).reshape(1)
            return (s >= 0).float() if self.output_mode == "bits" else s
        b = self.baseline if self.baseline is not None else b
        mask = m @ self.G
        masks = [torch.zeros_like(mask), mask, 1 - mask]
        if self.criteria != "c12":
            masks.append(self.G)
        if self.criteria == "c1234":
            masks.append(torch.ones_like(mask))
        M = torch.cat(masks)
        points = x * (1 - M) + b * M
        if (
            self.criteria == "c1234"
            and self.stable_gap
            and isinstance(self.model, nn.Sequential)
        ):
            # Accumulate the interaction residual before the final affine map.
            # This avoids amplifying a rounded scalar score twenty times.
            h = self.model[:-1](points)
            logits = self.model[-1](h).flatten()
            residual = (h[-1] - h[0]) - (h[3:-1] - h[0]).sum(0)
            gap = torch.nn.functional.linear(
                residual.unsqueeze(0), self.model[-1].weight
            ).flatten()
        else:
            logits = self.model(points).flatten()
        s, r, other = logits[:1], logits[1:2], logits[2:3]
        out = [
            s,
            r if self.c1_mode == "flip" else r - s - self.tau_c,
            -other - self.tau_s,
        ]
        if self.criteria != "c12":
            d = logits[3 : 3 + self.G.shape[0]] - s
            if not self.fixed_point:
                # Fixed-point circuit rows execute the same integer operations.
                # Float backends may use a different kernel for the last rows.
                identical = torch.all(points[3 : 3 + self.G.shape[0]] == x, dim=1)
                d = torch.where(identical, torch.zeros_like(d), d)
            m = m.flatten()
            low = -torch.max(-d - (1 - m) * self.L).reshape(1)
            out.extend([low - torch.max(d - m * self.L), low])
        z = torch.cat(out)
        if self.output_mode == "bits":
            z = (z >= 0).float()
        if self.criteria == "c1234":
            if not self.stable_gap or not isinstance(self.model, nn.Sequential):
                gap = logits[-1:] - s - d.sum()
            z = torch.cat([z, d * m, gap])
        return z

    def inputs(self, x, m, b):
        args = [x]
        if self.criteria != "inference":
            args.append(m)
            if self.baseline is None:
                args.append(b)
        return tuple(
            torch.as_tensor(v, dtype=torch.float32).reshape(1, -1) for v in args
        )


def export_onnx(module, path, *, fixed_point=False):
    if fixed_point:
        from copy import copy

        module = copy(module)
        module.fixed_point = True
    a, d = module.G.shape
    args = module.inputs(
        torch.linspace(-1, 1, d), torch.arange(a) < module.k, torch.linspace(1, 0, d)
    )
    names = ["x", "m", "b"][: len(args)]
    module.eval()
    from contextlib import nullcontext
    from importlib.util import find_spec

    context = nullcontext()
    if find_spec("onnx") is None:
        # Torch already serializes standard operators. Only custom functions
        # need the optional ONNX Script postprocessor. ORT checks the result.
        from unittest.mock import patch
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

        def standard_only(proto, custom):
            if custom:
                raise RuntimeError("Custom ops require onnx")
            return proto

        context = patch.object(onnx_proto_utils, "_add_onnxscript_fn", standard_only)
    with context:
        torch.onnx.export(
            module,
            args,
            str(path),
            input_names=names,
            output_names=["notice"],
            opset_version=17,
            dynamo=False,
        )
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    output = session.run(None, dict(zip(names, [v.numpy() for v in args])))[0]
    np.testing.assert_allclose(
        output, module(*args).detach().numpy(), atol=1e-5, rtol=0
    )
    return session
