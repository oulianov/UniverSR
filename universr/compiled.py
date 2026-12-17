"""The network compiled ahead of time with AOTInductor, so a process runs fused kernels without a torch.compile warm-up.

The network is compiled in parts: the velocity field, which a solver runs at every step, and the condition encoder, which it runs
once. The encoder has one part per input rate, because torch 2.10 compiles wrong kernels for a variable number of bins. A package
holds code only and reads the weights of the network it is loaded on, so one package serves every checkpoint of the same
architecture (merge LoRA adapters first). It takes up to MAX_CHUNKS chunks, all of one length, at any input rate.

    compile_network(model.model, "universr.pt2", frames)    # minutes, once per GPU generation and torch version
    model.load_compiled("universr.pt2")                                     # in every process
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from universr.models.unet import ConvNeXtUNetCond

MAX_CHUNKS = 16         # per batch; from 20, tensor sizes exceed 32 bits


def package_name() -> str:
    """Where a package for this torch version and GPU belongs, e.g. torch-2.10.0/sm_86/universr.pt2 (sm_80: A100; sm_86: A10)."""
    major, minor = torch.cuda.get_device_capability()
    return f"torch-{torch.__version__.split('+')[0]}/sm_{major}{minor}/universr.pt2"


class ConditionEncoder(nn.Module):
    """ConvNeXtUNetCond.encode_condition under autocast."""

    def __init__(self, net: ConvNeXtUNetCond, dtype: Optional[torch.dtype]):
        super().__init__()
        self.net, self.dtype = net, dtype

    def forward(self, y, sr_index):
        with torch.autocast(y.device.type, self.dtype, enabled=self.dtype is not None):
            return self.net.encode_condition(y, sr_index).float()


class VelocityField(nn.Module):
    """ConvNeXtUNetCond.predict under autocast."""

    def __init__(self, net: ConvNeXtUNetCond, dtype: Optional[torch.dtype]):
        super().__init__()
        self.net, self.dtype = net, dtype

    def forward(self, x, t, sr_index, y_cond):
        with torch.autocast(x.device.type, self.dtype, enabled=self.dtype is not None):
            return self.net.predict(x, t, sr_index, y_cond).float()


@torch.no_grad()
def compile_network(net: ConvNeXtUNetCond, path: str, frames: int, dtype: Optional[torch.dtype] = None) -> None:
    """Compile both parts for chunks of ``frames`` STFT frames and write the package (.pt2) to ``path``.

    The default, float32, matches PyTorch to 0.1%. bfloat16 is a third faster on an A10 but raises the generated band by 0.4 dB.
    """
    from torch._inductor import aot_compile
    from torch._inductor.package import package_aoti
    from torch.export import Dim, export

    options = {
        "aot_inductor.package": True,
        "aot_inductor.package_constants_in_so": False,
        # 256-bit CPU vectors: AVX-512 crashes on hosts without it. This torch also passes
        # -march=native, so build with a CXX that replaces it (-march=x86-64-v3).
        "cpp.simdlen": 256,
        # Channels-last moves depthwise convolutions to a much slower cuDNN kernel.
        "layout_optimization": False,
    }
    frames += -frames % net.strides
    device = next(net.parameters()).device
    # Guidance doubles the velocity field's batch.
    chunks, branches = Dim("chunks", min=1, max=MAX_CHUNKS), Dim("branches", min=1, max=2 * MAX_CHUNKS)
    sr_index = net.sr_index(net.sr_values_list[-1])
    x = torch.randn(2, 2, net.hr_freq_bins, frames, device=device)
    y_cond = torch.randn(2, net.cond_dim, frames, device=device)
    t = torch.zeros(1, device=device)
    parts = {"velocity": (VelocityField(net, dtype), (x, t, sr_index, y_cond), ({0: branches}, None, None, {0: branches}))}
    for bins in net.sr_to_lr_bins.values():
        y = torch.randn(2, 2, bins, frames, device=device)
        parts[f"condition_{bins}"] = (ConditionEncoder(net, dtype), (y, sr_index), ({0: chunks}, None))
    files = {}
    for name, (module, inputs, dynamic_shapes) in parts.items():
        exported = export(module, inputs, dynamic_shapes=dynamic_shapes, strict=False)
        files[name] = aot_compile(exported.module(), inputs, options=options)
        print(f"universr: compiled {name}", flush=True)
    package_aoti(str(path), files)


def load_compiled(net: ConvNeXtUNetCond, path: str):
    """The compiled (condition encoder, velocity field) of the package at ``path``, reading ``net``'s weights."""
    from torch._inductor.package.package import AOTICompiledModel

    # load_pt2 would also run the CUDA and compiler tools to compare versions, for 4 to 9 seconds.
    names = ["velocity", *(f"condition_{bins}" for bins in net.sr_to_lr_bins.values())]
    compiled = {name: AOTICompiledModel(torch._C._aoti.AOTIModelPackageLoader(str(path), name, False, 1, -1)) for name in names}
    tensors = {f"net.{name}": tensor.detach() for name, tensor in [*net.named_parameters(), *net.named_buffers()]}
    for run in compiled.values():
        run.load_constants({k: tensors[k] for k in run.get_constant_fqns()}, check_full_update=True, user_managed=True)
    return (lambda y, sr_index: compiled[f"condition_{y.shape[2]}"](y, sr_index)), compiled["velocity"]
