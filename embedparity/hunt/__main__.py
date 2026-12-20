from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from embedparity.core.engines import ENGINES
from embedparity.core.machine import write_json
from embedparity.hunt import models
from embedparity.hunt.attack.mutate import ROUNDS as MUTATION_ROUNDS
from embedparity.hunt.base import PINS, ROOT, WHERE, flags_path, hunt_pins, inputs_path, unfinished
from embedparity.hunt.commands.attack import run, run_applied, run_control, run_mutation, run_paths, run_traces
from embedparity.hunt.commands.prepare import (
    add_model,
    build_pins,
    make_flags,
    make_inputs,
    make_reference,
    read_help,
    run_cover,
)
from embedparity.hunt.commands.prove import run_harm, run_measure, run_prove
from embedparity.hunt.commands.report import run_verify, show
from embedparity.hunt.ledger import LEDGER, append, latest
from embedparity.hunt.triage import catalog, verify

# Set by the box session, where the laptop's leftovers also run under place "laptop" (DESIGN-HUNT 14.22)
ON_BOX = "EMBEDPARITY_ON_BOX"


def default_run(key: str, engine: str, where: str, device: str) -> str:
    # A finished stage is skipped, so the same command carries on after a crash or a power cut
    reference = ROOT / "reference" / key
    if not inputs_path(key).exists():
        make_inputs(key)
    if unfinished(reference.with_suffix(".npz"), reference.with_suffix(".json")):
        make_reference(key, device)
    if not flags_path(where, engine).exists():
        make_flags(where, engine, read_help(where, engine))
    default = ROOT / "runs" / where / key / engine / "default"
    if unfinished(default, default / "run.json"):
        run(key, engine, where, 0)
    return json.loads((default / "run.json").read_text(encoding="utf-8"))["status"]


def run_auto(key: str, engine: str, where: str, device: str, tasks: list[str]) -> None:
    place = Path(where) / key / engine
    status = default_run(key, engine, where, device)
    if status not in ("ok", "unstable"):
        # An engine that cannot start the model has no vectors to judge; the record says why
        return
    if status == "ok":
        default = ROOT / "runs" / place / "default"
        if unfinished(default / "mutation", default / "mutation" / "history.json"):
            run_mutation(key, engine, where, 0, MUTATION_ROUNDS, device)
        for name, stage in (("paths", run_paths), ("applied", run_applied), ("traces", run_traces)):
            if unfinished(ROOT / name / place, ROOT / name / place / "run.json"):
                stage(key, engine, where)
    # A server that kept dying has no vectors for the later stages, but its losses are proven like any finding
    run_prove(key, engine, where, device)
    if where == "laptop" and ON_BOX not in os.environ:
        # A rented box holds no logins, so its findings are searched from the laptop once they are pulled
        run_verify(key, engine, where)
    run_harm(key, engine, where, device, tasks)
    show(key, engine, where)


def run_campaign(where: str, device: str, tasks: list[str], keys: list[str], shard: str = "0/1") -> None:
    pins = hunt_pins()
    mine, boxes = (int(part) for part in shard.split("/"))
    # DESIGN-HUNT 14.17.2: each box takes the models whose place in the list falls to it
    chosen = [key for index, key in enumerate(keys or [e["key"] for e in pins["models"]]) if index % boxes == mine]
    for key in chosen:
        for engine, entry in pins["where"][where].items():
            if engine == "ollama" and key not in entry["library"]:
                continue
            print(f"=== {key} {engine} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
            # One process per pair: a crash or a leak in one cannot take the rest of the hunt with it
            command = [sys.executable, "-m", "embedparity.hunt", "auto", key, engine, where, "--device", device]
            done = subprocess.run([*command, *(arg for task in tasks for arg in ("--task", task))])
            print(f"exit {done.returncode}", flush=True)
    show()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="embedparity.hunt")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pin")
    commands.add_parser("fields")
    commands.add_parser("cover").add_argument("--gpu-bytes", type=float, required=True)
    commands.add_parser("inputs").add_argument("key")
    reference = commands.add_parser("reference")
    reference.add_argument("key")
    reference.add_argument("--device", default="cpu")
    flags = commands.add_parser("flags")
    flags.add_argument("where", choices=WHERE)
    flags.add_argument("engine", choices=ENGINES)
    flags.add_argument("help_file", type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("key")
    runner.add_argument("engine", choices=ENGINES)
    runner.add_argument("where", choices=WHERE)
    runner.add_argument("--config", type=int, default=0)
    for name in ("mutate", "control", "paths", "applied", "traces"):
        command = commands.add_parser(name)
        command.add_argument("key")
        command.add_argument("engine", choices=ENGINES)
        command.add_argument("where", choices=WHERE)
        if name == "mutate":
            command.add_argument("--config", type=int, default=0)
        if name == "applied":
            command.add_argument("--without-exports", action="store_true")
        if name == "control":
            command.add_argument("--attempt", type=int, default=1)
            command.add_argument("--also", action="append", default=[])
        if name == "mutate":
            command.add_argument("--rounds", type=int, default=5)
            command.add_argument("--device", default="cpu")
    for name in ("prove", "verify", "harm", "auto", "measure"):
        command = commands.add_parser(name)
        command.add_argument("key")
        command.add_argument("engine", choices=ENGINES)
        command.add_argument("where", choices=WHERE)
        command.add_argument("--device", default="cpu")
        command.add_argument("--task", action="append", default=[])
    campaign = commands.add_parser("campaign")
    campaign.add_argument("where", choices=WHERE)
    campaign.add_argument("--device", default="cpu")
    campaign.add_argument("--task", action="append", default=[])
    campaign.add_argument("--model", action="append", default=[])
    campaign.add_argument("--shard", default="0/1")
    commands.add_parser("ledger")
    catalog_command = commands.add_parser("catalog")
    catalog_command.add_argument("roots", type=Path, nargs="*", default=[ROOT])
    catalog_command.add_argument("--out", type=Path, default=Path("findings"))
    verdict = commands.add_parser("verdict")
    verdict.add_argument("finding")
    verdict.add_argument("verdict", choices=verify.VERDICTS)
    verdict.add_argument("--reader", required=True)
    verdict.add_argument("--reason", required=True)
    verdict.add_argument("--link", default=None)
    upstream = commands.add_parser("upstream")
    upstream.add_argument("finding")
    upstream.add_argument("state", choices=list(catalog.UPSTREAM))
    upstream.add_argument("--link", required=True)
    upstream.add_argument("--quote", default=None)
    advertised = commands.add_parser("advertised")
    advertised.add_argument("engine", choices=ENGINES)
    advertised.add_argument("source", type=Path)
    adding = commands.add_parser("add-model")
    for name in ("key", "name", "revision", "why"):
        adding.add_argument(name)
    args = parser.parse_args(argv)
    if args.command == "prove":
        run_prove(args.key, args.engine, args.where, args.device)
    elif args.command == "verify":
        run_verify(args.key, args.engine, args.where)
    elif args.command == "harm":
        run_harm(args.key, args.engine, args.where, args.device, args.task)
    elif args.command == "auto":
        run_auto(args.key, args.engine, args.where, args.device, args.task)
    elif args.command == "measure":
        # DESIGN-HUNT 14.22, stage 1: the default server scored whole, nothing hunted
        if default_run(args.key, args.engine, args.where, args.device) == "ok":
            run_measure(args.key, args.engine, args.where, args.device)
    elif args.command == "campaign":
        run_campaign(args.where, args.device, args.task, args.model, args.shard)
    elif args.command == "ledger":
        show()
    elif args.command == "catalog":
        print(json.dumps(catalog.build(args.roots, args.out)), flush=True)
    elif args.command == "verdict":
        if args.finding not in latest(ROOT / LEDGER):
            raise SystemExit(f"{args.finding} is not in the ledger")
        signed = {"verdict": args.verdict, "reader": args.reader, "reason": args.reason, "link": args.link}
        said = {**catalog.readings(latest(ROOT / LEDGER)[args.finding]), args.reader: signed}
        append(ROOT / LEDGER, args.finding, "read", verdict=signed, verdicts=said)
    elif args.command == "upstream":
        if args.finding not in latest(ROOT / LEDGER):
            raise SystemExit(f"{args.finding} is not in the ledger")
        # Only an open report may stand without the maintainers' own words
        if args.state != "reported" and not args.quote:
            raise SystemExit(f"{args.state} needs --quote, the maintainers' own words")
        answer = {"state": args.state, "link": args.link, "quote": args.quote}
        append(ROOT / LEDGER, args.finding, "upstream", upstream=answer)
    elif args.command == "advertised":
        out = ROOT / "models" / f"{args.engine}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        listed = models.advertised(args.source)
        write_json(out, {"source": str(args.source), "models": listed})
        for entry in listed:
            print(json.dumps(entry), flush=True)
    elif args.command == "add-model":
        add_model(args.key, args.name, args.revision, args.why)
    elif args.command == "cover":
        run_cover(args.gpu_bytes)
    elif args.command == "fields":
        models.make_field_values()
    elif args.command == "pin":
        if PINS.exists():
            raise FileExistsError(f"Refusing to overwrite {PINS}")
        pins = build_pins()
        write_json(PINS, pins)
        print(json.dumps(pins["where"], indent=1), flush=True)
    elif args.command == "inputs":
        make_inputs(args.key)
    elif args.command == "reference":
        make_reference(args.key, args.device)
    elif args.command == "flags":
        make_flags(args.where, args.engine, args.help_file)
    elif args.command == "mutate":
        run_mutation(args.key, args.engine, args.where, args.config, args.rounds, args.device)
    elif args.command == "paths":
        run_paths(args.key, args.engine, args.where)
    elif args.command == "applied":
        run_applied(args.key, args.engine, args.where, args.without_exports)
    elif args.command == "traces":
        run_traces(args.key, args.engine, args.where)
    elif args.command == "control":
        run_control(args.key, args.engine, args.where, args.attempt, tuple(args.also))
    else:
        run(args.key, args.engine, args.where, args.config)


if __name__ == "__main__":
    main()
