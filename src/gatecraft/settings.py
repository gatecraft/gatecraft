# src/gatecraft/settings.py
#
# GateCraft settings: built-in defaults, overridden by gatecraft.yaml at the
# repo root (or GATECRAFT_CONFIG) and by GATECRAFT_* environment variables.

import os
from pathlib import Path

DEFAULTS = {
    "activation": {"width": 16, "frac": 8},
    "default_quant": {
        "fp16": {"width": 16, "frac": 8},
        "bf16": {"width": 16, "frac": 8},
        "fp32": {"width": 16, "frac": 8},
        "float16": {"width": 16, "frac": 8},
        "float32": {"width": 16, "frac": 8},
    },
    "max_pes": 256,
    "auto_systolic": True,
    "pwl": {"segments": 64, "slope_frac": 16, "geo_mantissa": 8, "exp_clamp": 8},
    "scale_shift": 16,
    "clock_period": "10ns",
    "norm_eps": 1e-5,
    "rope": {"base": 10000.0, "max_seq": 2048},
    "stream": {"weights": None, "burst": 1},
    "sim_timeouts": {
        "unit": 600,
        "sim": 1800,
        "heavy": 5400,
        "verilator": 21600,
        "iverilog": 3600,
    },
    "sim_build_timeouts": {"verilator": 1800, "iverilog": 600},
    "verilator_flags": ["-O1", "-j", "8", "-Wno-fatal", "-Wno-WIDTHEXPAND"],
    "verbose": True,
}

_ENV_MAP = {
    "GATECRAFT_MAX_PES": ("max_pes", int),
    "GATECRAFT_ACTIVATION_WIDTH": (("activation", "width"), int),
    "GATECRAFT_ACTIVATION_FRAC": (("activation", "frac"), int),
    "GATECRAFT_AUTO_SYSTOLIC": ("auto_systolic", lambda v: v.lower() in ("1", "true", "yes", "on")),
    "GATECRAFT_PWL_SEGMENTS": (("pwl", "segments"), int),
    "GATECRAFT_EXP_CLAMP": (("pwl", "exp_clamp"), int),
    "GATECRAFT_DMA_BURST": (("stream", "burst"), int),
    "GATECRAFT_VERBOSE": ("verbose", lambda v: v.lower() in ("1", "true", "yes", "on")),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            out[k] = _merge(base[k], v)
        else:
            out[k] = v
    return out


def _env_overrides(data):
    out = dict(data)
    for env, (key, cast) in _ENV_MAP.items():
        if env not in os.environ:
            continue
        if isinstance(key, tuple):
            out[key[0]] = dict(out[key[0]])
            out[key[0]][key[1]] = cast(os.environ[env])
        else:
            out[key] = cast(os.environ[env])
    return out


class Settings:
    """Attribute access over a merged settings dict."""

    def __init__(self, data):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        data = object.__getattribute__(self, "_data")
        if name in data:
            return data[name]
        raise AttributeError(f"unknown setting '{name}'")

    def as_dict(self):
        return object.__getattribute__(self, "_data")

    def activation_format(self):
        from .gir import Fixed

        a = self.activation
        return Fixed(int(a["width"]), int(a["frac"]), True)

    def quant_fmts(self):
        from .gir import Fixed

        return {k: Fixed(int(v["width"]), int(v["frac"]), True)
                for k, v in self.default_quant.items()}


def load_settings(config_path=None):
    """Merge DEFAULTS + gatecraft.yaml (+ GATECRAFT_* env) into a Settings."""
    import yaml

    data = dict(DEFAULTS)
    if config_path is None and "GATECRAFT_CONFIG" in os.environ:
        config_path = os.environ["GATECRAFT_CONFIG"]
    path = None
    if config_path:
        path = Path(config_path)
    else:
        canonical = _repo_root() / "conf" / "gatecraft.yaml"
        legacy = _repo_root() / "gatecraft.yaml"
        path = canonical if canonical.is_file() else legacy
    if path is not None and path.is_file():
        with open(path) as fh:
            data = _merge(data, yaml.safe_load(fh) or {})
    return Settings(_env_overrides(data))


settings = load_settings()
