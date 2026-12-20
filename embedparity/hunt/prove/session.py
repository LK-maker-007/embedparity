from __future__ import annotations

import gc
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from embedparity.core import engines
from embedparity.core.engines import Served
from embedparity.core.reference import fetch_snapshot
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.paths import discover
from embedparity.hunt.base import (
    ROOT,
    config_id,
    folder,
    hunt_pins,
    load_probes,
    local_copy,
    model,
    saved_flags,
    served_engine,
)
from embedparity.hunt.judge.declared import declared
from embedparity.hunt.judge.disputes import disputed_inputs
from embedparity.hunt.ledger import Finding
from embedparity.hunt.models import field_values
from embedparity.hunt.prove.bench import Bench
from embedparity.hunt.prove.imitate import Settings, Twin, find_truth


class Session:
    def __init__(self, key: str, engine: str, where: str, device: str) -> None:
        self.key, self.engine, self.where, self.device = key, engine, where, device
        self.pins = hunt_pins()
        self.entry = model(self.pins, key)
        self.snapshot = fetch_snapshot(self.entry["name"], self.entry["revision"])
        self.out = ROOT / "prove" / where / key / engine
        self.started: dict[str, tuple[Served, list[list[str]]]] = {}
        probes = load_probes(key)
        arrays = np.load(ROOT / "reference" / f"{key}.npz")
        ref_ids = json.loads((ROOT / "reference" / f"{key}.ids.json").read_text(encoding="utf-8"))
        self.twin = Twin(self.snapshot, probes[0].text, ref_ids[0], device, field_values())
        natural = [i for i, p in enumerate(probes) if p.family == "natural"][:20]
        truth = find_truth(self.twin, [ref_ids[i] for i in natural], arrays["ref"][natural])
        if truth is None:
            raise ValueError(f"{key}: no single setting makes the plain model agree with its reference")
        self.truth: Settings = truth
        here = self.pins["where"][where]
        library = here.get("ollama", {}).get("library", {})
        saved = ROOT / "paths" / where / key / engine / "paths.json"
        files = json.loads(saved.read_text(encoding="utf-8"))["repo_files"] if saved.exists() else []
        self.bench = Bench(
            engine,
            probes,
            arrays["ref"],
            arrays["floor"],
            ref_ids,
            arrays["counts"].tolist(),
            self.open,
            lambda texts: self.twin.encode_texts(self.truth, texts),
            self.twin.ids,
            discover(engine, saved_flags(where, engine, "preserving"), files),
            # An engine this machine never pulled is left out: its image costs more than its one row tells
            tuple(
                e
                for e in here
                if e != engine and (e != "ollama" or key in library) and engines.pulled(here[e]["images"])
            ),
            frozenset(disputed_inputs(self.entry, probes, ref_ids)),
            declared(self.snapshot),
        )

    def round_bench(self, folder: Path) -> Bench:
        mutants = json.loads((folder / "mutants.json").read_text(encoding="utf-8"))
        probes = [Probe(p["id"], p["family"], p["text"], p["meta"]) for p in mutants]
        ids = [self.twin.ids(p.text) for p in probes]
        return replace(
            self.bench,
            probes=probes,
            ref=np.load(folder / "ref.npy"),
            floor=np.load(folder / "floor.npy"),
            ref_ids=ids,
            counts=[min(len(i), self.truth["max_length"]) for i in ids],
            disputed=frozenset(disputed_inputs(self.entry, probes, ids)),
        )

    @contextmanager
    def open(self, engine: str, config: Config, files: str) -> Iterator[Served]:
        local = local_copy(self.key, self.snapshot) if files != "hub" else None
        out = self.out / "servers" / folder(f"{engine}-{config_id(config)}-{files}")
        if self.device.startswith("cuda"):
            # Blocks the twins freed stay reserved by this process; on a 24 GB card the engine then cannot start
            gc.collect()
            torch.cuda.empty_cache()
        before = len(engines.LAUNCHED)
        with served_engine(self.pins, self.entry, engine, self.where, out, config, model_dir=local) as served:
            self.started[repr((engine, config, files))] = (served, engines.LAUNCHED[before:])
            yield served

    def launched(self, finding: Finding, config: Config) -> tuple[Served, list[list[str]]]:
        key = repr((finding.engine, config, finding.files))
        if key not in self.started:
            with self.open(finding.engine, config, finding.files):
                pass
        return self.started[key]
