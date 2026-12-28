"""One loader contract for native ASE and TorchSim models."""

from __future__ import annotations

import inspect
from functools import cached_property
from pathlib import Path

from . import presets
from .md_eager import _ase_runner as ase_runner, _torchsim_runner as ts_runner


class StressUnavailable(ValueError):
    """The model provides no stress prediction for pressure scoring."""


def _accepts(factory, keyword):
    parameter = inspect.signature(factory).parameters.get(keyword)
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    )


class Adapter:
    """Resolve optional loader features without importing the other MD backend."""

    def __init__(self, args):
        self.args = args
        self.torchsim = args.backend == "torchsim"
        self.runner = ts_runner if self.torchsim else ase_runner
        self.device = args.device
        self.dtype = None
        if args.model in presets.PRESETS:
            self.module, self.factory = presets.loader(args, self.runner.load_module)
            self.module_file = Path(self.module.__file__).resolve()
            self.stress_factory = self.factory
            return
        # A drive letter in a Windows path is not a factory separator.
        path, separator, attr = args.model.rpartition(":")
        if not separator or (len(path) == 1 and attr.startswith(("/", chr(92)))):
            path, attr = args.model, ""
        kind = "model" if self.torchsim else "calculator"
        self.module = self.runner.load_module(path)
        self.module_file = Path(self.module.__file__).resolve()
        standard = "make_" + kind
        accelerated = "make_accelerated_" + kind
        if not attr:
            attr = accelerated if args.accelerated and hasattr(self.module, accelerated) else standard
        self.factory = getattr(self.module, attr, None)
        if not callable(self.factory):
            raise ValueError(f"{path} must define a callable {attr}() for {args.backend}")
        if args.accelerated and attr != accelerated and not _accepts(self.factory, "accelerated"):
            raise ValueError(f"--accelerated requires {accelerated}() or an accelerated= loader argument")
        self.stress_factory = getattr(self.module, "make_pressure_" + kind, None)
        if self.stress_factory is None and _accepts(self.factory, "compute_stress"):
            self.stress_factory = self.factory

    def _create(self, factory, stress=False):
        kwargs = {}
        if _accepts(factory, "accelerated"):
            kwargs["accelerated"] = self.args.accelerated
        if _accepts(factory, "compute_stress"):
            kwargs["compute_stress"] = stress
        if _accepts(factory, "device"):
            kwargs["device"] = self.device
        if self.torchsim and _accepts(factory, "dtype"):
            kwargs["dtype"] = self.dtype
        model = factory(**kwargs)
        if self.torchsim:
            import torch
            actual = torch.device(model.device)
            if actual.type != self.device.type or (
                self.device.index is not None and actual.index not in (None, self.device.index)
            ):
                raise ValueError(f"Loader returned a model on {actual}, requested {self.device}")
            ts_runner.validate_model_configuration(model, actual, self.dtype, allow_stress=True)
        else:
            if stress:
                if not callable(getattr(model, "get_stress", None)):
                    raise StressUnavailable("The pressure calculator must implement ASE stress")
            else:
                ase_runner.validate_calculator(model, allow_stress=True)
            actual = getattr(model, "device", None)
            if self.device:
                if actual is None and self.device != "cpu" and "device" not in kwargs:
                    raise ValueError("Add a device= parameter to the ASE loader to select an accelerator")
                if actual is not None and str(actual) != self.device:
                    if not ({str(actual), self.device} <= {"cuda", "cuda:0"}):
                        raise ValueError(f"ASE calculator is on {actual}, requested {self.device}")
        return model

    @cached_property
    def model(self):
        ase_runner.configure_strict_torch_precision()
        if self.torchsim:
            import torch
            import torch_sim  # noqa: F401 - fail before starting MD if missing

            self.device = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            if self.device.type == "cuda":
                if not torch.cuda.is_available():
                    raise ValueError("CUDA is unavailable. Try --device cpu with a CPU-compatible model.")
                if self.device.index is not None:
                    torch.cuda.set_device(self.device)
            self.dtype = getattr(torch, self.args.dtype)
        elif self.device is None and _accepts(self.factory, "device"):
            default = inspect.signature(self.factory).parameters["device"].default
            self.device = "cpu" if default is inspect.Parameter.empty else default
        return self._create(self.factory)

    @property
    def runtime_device(self):
        """Expose the resolved device when the model or its loader identifies it."""
        actual = getattr(self.model, "device", None)
        if actual is None:
            actual = self.device
        if actual is None:
            return None
        if self.torchsim and str(actual) == "cuda":
            import torch

            return f"cuda:{torch.cuda.current_device()}"
        return str(actual)

    @cached_property
    def pressure_model(self):
        primary = self.model
        model = self._create(self.stress_factory, stress=True) if self.stress_factory else primary
        if self.torchsim:
            if getattr(model, "compute_stress", None) is False:
                raise StressUnavailable("Provide make_pressure_model() or accept compute_stress= in the loader")
        elif "stress" not in model.implemented_properties:
            raise StressUnavailable("Provide make_pressure_calculator() or accept compute_stress= in the loader")
        return model

    def predict(self, atoms):
        model = self.model
        if self.torchsim:
            from paper_v2_configs.e_f_rmses.rmse_torchsim_scripts.torchsim_rmse import predict

            return predict(model, atoms, self.device, self.dtype)
        from paper_v2_configs.e_f_rmses.rmse_ase_scripts.ase_rmse import predict

        return predict(model, atoms)

    def stress(self, atoms):
        model = self.pressure_model
        if self.torchsim:
            import torch_sim as ts

            result = model(ts.initialize_state(atoms, self.device, self.dtype))
            if "stress" not in result:
                raise StressUnavailable("TorchSim prediction contains no stress tensor")
            return result["stress"].detach().cpu().numpy().copy()
        frame = atoms.copy()
        frame.calc = model
        return frame.get_stress(voigt=False, include_ideal_gas=False)

    def run_md(self, system, meta, reference, output, *, progress=None):
        """Report completed MD steps as progress(done, total) when requested."""
        from argparse import Namespace

        model = self.model
        mode = "accelerated" if self.args.accelerated else "eager"
        args = Namespace(model_name=self.args.name, output_root=output, no_progress=True,
                         no_warmup=False, device=self.device, force=self.args.resume, progress=progress,
                         max_steps=10 if self.args.quick else None,
                         engine_label=f"{self.args.backend}+custom-{mode}")
        kwargs = (dict(model=model, device=self.device, dtype=self.dtype)
                  if self.torchsim else dict(calculator=model))
        self.runner.run_system(name=system, meta=meta, init_file=reference, args=args,
                               metadata_file=self.args.metadata, ref_root=reference.parent.parent, **kwargs)
