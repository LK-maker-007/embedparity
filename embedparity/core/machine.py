from __future__ import annotations

import json
import os
import re
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class Machine:
    device: str
    cpus: tuple[int, ...]
    memory: str
    attention: str

    @property
    def cpu_set(self) -> str:
        return ",".join(str(cpu) for cpu in self.cpus)


def parse_cpus(text: str) -> tuple[int, ...]:
    cpus: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        if not first.isdigit() or (last and not last.isdigit()) or int(last or first) < int(first):
            raise ValueError(f"EMBEDPARITY_CPUS={text!r} is not a CPU list such as 0-7 or 0,2,4-6")
        cpus.extend(range(int(first), int(last or first) + 1))
    if len(set(cpus)) != len(cpus):
        raise ValueError(f"EMBEDPARITY_CPUS={text!r} names a CPU twice")
    return tuple(sorted(cpus))


def machine_from_env(environ: Mapping[str, str]) -> Machine:
    device = environ.get("EMBEDPARITY_DEVICE", "cpu")
    memory = environ.get("EMBEDPARITY_MEMORY", "8g")
    attention = environ.get("EMBEDPARITY_ATTENTION", "math")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"EMBEDPARITY_DEVICE={device!r} is neither cpu nor cuda")
    if not re.fullmatch(r"[1-9][0-9]*[kmg]", memory):
        raise ValueError(f"EMBEDPARITY_MEMORY={memory!r} is not a Docker memory size such as 8g")
    if attention not in ("math", "efficient"):
        raise ValueError(f"EMBEDPARITY_ATTENTION={attention!r} is neither math nor efficient")
    return Machine(device, parse_cpus(environ.get("EMBEDPARITY_CPUS", "0-3")), memory, attention)


MACHINE = machine_from_env(os.environ)


def machine_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "code": os.environ.get("EMBEDPARITY_CODE", "unrecorded"),
        "device": MACHINE.device,
        "cpus": list(MACHINE.cpus),
        "memory": MACHINE.memory,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    if MACHINE.device == "cuda":
        record |= {
            "attention": MACHINE.attention,
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch_cuda": torch.version.cuda,
            "fp32_precision": {
                "global": torch.backends.fp32_precision,
                "matmul": torch.backends.cuda.matmul.fp32_precision,
                "cudnn": torch.backends.cudnn.fp32_precision,
            },
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "sdp": {
                "math": torch.backends.cuda.math_sdp_enabled(),
                "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
            },
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }
    return record


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
