from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from embedparity.core import engines
from embedparity.core.engines import EXTRA_BODY, HEALTH, InputsRejected
from embedparity.core.gate import TAU
from embedparity.core.machine import write_json
from embedparity.hunt.attack.client import ROUTES, route_body
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.attack.passes import SEED
from embedparity.hunt.base import (
    ROOT,
    code_record,
    config_id,
    folder,
    load_pass,
    local_copy,
    pair_tau,
    run_dir,
    run_limits,
    unfinished,
)
from embedparity.hunt.commands.report import show
from embedparity.hunt.judge import own_code
from embedparity.hunt.judge.disputes import raw_ids
from embedparity.hunt.judge.oracles import row_cosines
from embedparity.hunt.ledger import DEFAULT, LEDGER, UNSTEADY, Finding, append, collect, collect_round, latest
from embedparity.hunt.prove import harm, repro, scan, sequence
from embedparity.hunt.prove.bench import Bench, by_server, sample
from embedparity.hunt.prove.confirm import confirm
from embedparity.hunt.prove.imitate import explain, explain_lengths
from embedparity.hunt.prove.localise import localise, localise_setting
from embedparity.hunt.prove.loud import confirm_loud, shrink_loud
from embedparity.hunt.prove.session import Session
from embedparity.hunt.prove.shrink import shrink

IMITABLE = ("R", "N", "P", "S7")
# Two kernels round one text differently, so a 16-bit row is a fault only past this many times the reference's loss
ROUNDING_RATIO = 3


def imitate(session: Session, bench: Bench, finding: Finding) -> dict[str, Any]:
    which = finding.oracle.partition("/")[2] or "served"
    vectors, status = load_pass(Path(finding.source), which)
    rng = np.random.default_rng(SEED)
    failing = set(finding.failing)
    usable = [
        i
        for i, probe in enumerate(bench.probes)
        if status[i] == 200 and np.isfinite(vectors[i]).all() and probe.id not in bench.disputed and probe.text
    ]
    wrong = [i for i in usable if bench.probes[i].id in failing]
    right = [i for i in usable if bench.probes[i].id not in failing]
    # The inputs that pass must still agree, or a change that breaks them would look like the cause
    picked = sorted(int(i) for part in (wrong, right) for i in rng.permutation(part)[:20])
    texts = [bench.probes[i].text for i in picked]
    ids = [bench.ref_ids[i] for i in picked]
    raw = raw_ids(session.snapshot, texts)
    found = explain(session.twin, session.truth, ids, vectors[picked], raw, finding.oracle == "N", finding.tau)
    if finding.oracle == "N" and found["cause"] is None:
        # Half the rows above were picked because they pass, which would narrow the spread
        drawn = [int(i) for i in rng.permutation(usable)[:40]]
        found = {
            **found,
            **explain_lengths(session.twin, session.truth, [bench.ref_ids[i] for i in drawn], vectors[drawn]),
        }
    return found


def beyond_rounding(session: Session, bench: Bench, finding: Finding) -> tuple[list[str], list[list[float]]]:
    # DESIGN-HUNT 4: the same texts through the reference at the engine's own type show what rounding alone costs
    index = [bench.index[pid] for pid in finding.failing]
    ref = bench.ref[index].astype(np.float64)
    served = load_pass(Path(finding.source), "served")[0][index].astype(np.float64)
    ids = [bench.ref_ids[i] for i in index]
    own = session.twin.encode(session.truth, ids, dtype=finding.config.value).astype(np.float64)
    losses = np.stack([1 - row_cosines(served, ref), 1 - row_cosines(own, ref)], axis=1)
    kept = [pid for pid, (a, b) in zip(finding.failing, losses, strict=True) if not a <= ROUNDING_RATIO * b]
    return kept, losses.tolist()


def reproduce(session: Session, bench: Bench, finding: Finding, small: dict[str, Any] | None) -> dict[str, Any]:
    oracle = finding.oracle.split("/")[0]
    route = next(r for r in ROUTES[finding.engine] if r.path == finding.route)
    out = session.out / "repro" / finding.id
    extra = {**EXTRA_BODY.get(finding.engine, {}), **finding.request}
    own = own_code.ships_code(session.snapshot)
    width = bench.ref.shape[1]
    asked = width // 2 if oracle == "D" else None
    position = 0

    def step(config: Config, bodies: list[list[str]], request: dict[str, Any]) -> tuple[list[str], str, list[Any]]:
        served, launched = session.launched(finding, config)
        pull = served.served_model if finding.engine == "ollama" else None
        lines = repro.server_lines(finding.engine, launched, served.base_url, pull)
        sent = [{**route_body(route, served.served_model, texts), **request} for texts in bodies]
        return lines, served.base_url + route.path, sent

    caches = {"CACHE": str(engines.DATA), "HF_HUB": str(Path.home() / ".cache" / "huggingface" / "hub")}
    if oracle == "L" and small and small["unit"] == "request":
        lines, url, [body] = step(finding.config, [small["texts"]], extra)
        health = url.removesuffix(route.path) + HEALTH[finding.engine]
        repro.write_loud(out, lines, url, health, body, small["kind"], small["signature"])
        check = [sys.executable, str(out / "check.py")]
        return {**repro.run(out, check, {**os.environ, **caches}), "kind": "loud", "files": str(out)}
    if small and small["unit"] == "sequence":
        lines, url, [body] = step(finding.config, [["x"]], extra)
        key = next(name for name, value in body.items() if value == ["x"])
        sequence.write(out, lines, url, body, key, small, finding.tau)
        check = [sys.executable, str(out / "check.py")]
        return {**repro.run(out, check, {**os.environ, **caches}), "kind": "sequence", "files": str(out)}
    if oracle == "A-effect":
        kind = "setting"
        # One refused text fails the whole request, so only texts this setting accepted in the hunt are sent
        case = Path(finding.source) / folder(f"{finding.kind}:{finding.config.changed}={finding.config.value}")
        taken = np.load(case / "served-status.npy") == 200
        texts = [bench.probes[i].text for i in sample(bench, finding) if taken[i]][:3]
        plain = EXTRA_BODY.get(finding.engine, {})
        steps = [step(finding.config, [texts], extra), step(Config(finding.engine), [texts], plain)]
    elif small and small["unit"] == "input" and oracle != "T":
        kind, texts = "length" if oracle == "N" else "reference", [small["text"]]
        steps = [step(finding.config, [texts], {**extra, **({"dimensions": asked} if asked else {})})]
    elif small and small["unit"] == "batch":
        kind, texts, position = "batch", [small["text"]], small["position"]
        batch = [*small["neighbours"][:position], small["text"], *small["neighbours"][position:]]
        steps = [step(finding.config, [batch, texts], extra)]
    else:
        return {"shown": None, "detail": f"no script is written for a {finding.oracle} finding"}
    repro.write(out, kind, steps, texts, session.entry, finding.tau, own, asked, position)
    check = [sys.executable, str(out / "check.py")]
    if own and kind in ("reference", "length"):
        local = own_code.with_code(local_copy(session.key, session.snapshot), session.entry.get("code", {}))
        gpu = session.device.startswith("cuda")
        command = own_code.container(local, out, run_limits(gpu, session.where), gpu, {"MODEL": "/model"})
        check = [*command, "python", "/work/check.py"]
    return {**repro.run(out, check, {**os.environ, **caches}), "kind": kind, "files": str(out)}


def mutation_rounds(key: str, engine: str, where: str) -> list[Path]:
    return sorted((ROOT / "runs" / where / key / engine / "default" / "mutation").glob("round-*"))


def run_prove(key: str, engine: str, where: str, device: str) -> None:
    session = Session(key, engine, where, device)
    families = {probe.id: probe.family for probe in session.bench.probes}
    found, dismissed = collect(key, engine, where, families, session.bench.disputed)
    prove_set(session, session.bench, found, dismissed)
    shown = {finding.oracle for finding in found if finding.path == DEFAULT and finding.oracle in UNSTEADY}
    for round_folder in mutation_rounds(key, engine, where):
        # A round is its own set of inputs, so it replays its own batches against its own reference
        bench = session.round_bench(round_folder)
        found, dismissed = collect_round(round_folder, key, engine, where, bench.disputed)
        prove_set(session, bench, [finding for finding in found if finding.oracle not in shown], dismissed)
    show(key, engine, where)


def prove_set(session: Session, bench: Bench, found: list[Finding], dismissed: list[Finding]) -> None:
    ledger, engine = ROOT / LEDGER, session.engine
    known = latest(ledger)
    for finding in dismissed:
        # The same name can also hold inputs that are not disputed, so a dismissal keeps its own line
        name = f"{finding.id}-disputed"
        if name not in known:
            reason = "the reference tokenizer disagrees with the model's own tokenizer.json"
            append(ledger, name, "dismissed", reason=reason, **asdict(finding))
    charged = []
    for finding in found:
        if finding.id not in known:
            if (
                finding.oracle == "R"
                and finding.config.changed == "--dtype"
                and str(finding.config.value).endswith("16")
            ):
                kept, losses = beyond_rounding(session, bench, finding)
                if not kept:
                    if (name := f"{finding.id}-rounding") not in known:
                        reason = "the reference loses as much on these texts when it runs at this type"
                        append(ledger, name, "dismissed", reason=reason, **asdict(finding), losses=losses)
                    continue
                finding = replace(finding, failing=tuple(kept))
            append(ledger, finding.id, "found", **asdict(finding), code=code_record())
        charged.append(finding)
    found = charged

    def waiting(stage: str, only: bool = True) -> list[Finding]:
        now = latest(ledger)
        for entry in now.values():
            # A script that did not show its finding is written and run again on the next prove
            if (entry.get("reproduce") or {}).get("shown") is False:
                del entry["reproduce"]
        return [
            f for f in found if stage not in now[f.id] and (not only or now[f.id]["confirm"]["state"] == "confirmed")
        ]

    todo = waiting("confirm", only=False)
    for finding in [finding for finding in todo if finding.oracle.startswith("L")]:
        result = confirm_loud(bench, finding)
        append(ledger, finding.id, result["state"], confirm=result)
    todo = [finding for finding in todo if not finding.oracle.startswith("L")]
    replayed = [finding for finding in todo if sequence.depends_on_history(finding)]
    quick = [finding for finding in todo if finding not in replayed]
    for finding_id, result in (confirm(bench, quick) if quick else {}).items():
        append(ledger, finding_id, result["state"], confirm=result)
    for _, group in by_server(replayed):
        for finding_id, result in sequence.confirm_sequence(bench, group).items():
            append(ledger, finding_id, result["state"], confirm=result)
    for finding in [finding for finding in waiting("shrink") if finding.oracle.startswith("L")]:
        small = shrink_loud(bench, finding, latest(ledger)[finding.id]["confirm"])
        append(ledger, finding.id, "shrunk" if small["unit"] else "confirmed", shrink=small)
    whole = []
    for first, group in by_server([finding for finding in waiting("shrink") if not finding.oracle.startswith("L")]):
        with session.open(engine, first.config, first.files) as served:
            for finding in group:
                confirmed = latest(ledger)[finding.id]["confirm"]
                small = shrink(bench, finding, served, confirmed["steady"])
                if small["unit"] is None and confirmed.get("unit") == "sequence":
                    whole.append(finding)
                    continue
                append(ledger, finding.id, "shrunk" if small["unit"] else "confirmed", shrink=small)
    for first, group in by_server(whole):
        # One server's findings are one sequence, and each try at shrinking it costs a server
        small = sequence.shrink_sequence(bench, first)
        for finding in group:
            append(ledger, finding.id, "shrunk" if small["unit"] else "confirmed", shrink=small)
    for finding in waiting("imitate"):
        if finding.oracle.split("/")[0] in IMITABLE:
            append(ledger, finding.id, "compared", imitate=imitate(session, bench, finding))
    now = latest(ledger)
    # A cause the reference already named needs no search over every path, and each path is a server start
    cases = {
        f.id: (f, now[f.id]["shrink"]["text"])
        for f in waiting("localise")
        if now[f.id]["shrink"]["unit"] == "input" and not (now[f.id].get("imitate") or {}).get("cause")
    }
    for finding_id, result in (localise(bench, cases) if cases else {}).items():
        append(ledger, finding_id, "localised", localise=result)
    for finding in waiting("localise"):
        if finding.oracle == "A-effect":
            append(ledger, finding.id, "localised", localise=localise_setting(bench, finding))
    ran: dict[str, dict[str, Any]] = {}
    for finding in waiting("reproduce"):
        small, server = latest(ledger)[finding.id]["shrink"], repr((finding.config, finding.files))
        if small["unit"] == "sequence" and server in ran:
            result = {**ran[server], "same_script_for": finding.id}
        else:
            result = reproduce(session, bench, finding, small)
        if small["unit"] == "sequence":
            ran[server] = result
        append(ledger, finding.id, "proven" if result["shown"] else "confirmed", reproduce=result)


# A reported label that differs from the request or the declaration has no vector cost of its own (14.17.5)
LABELS = ("A-reported", "A-declared")
LABEL_REASON = "a label, not vectors: if the vectors follow the wrong setting, R fails and is scored there"


def run_harm(key: str, engine: str, where: str, device: str, tasks: list[str]) -> None:
    ledger = ROOT / LEDGER
    servers: dict[str, list[str]] = {}
    now = latest(ledger)
    for finding_id, line in now.items():
        here = (line.get("model"), line.get("engine"), line.get("where")) == (key, engine, where)
        if not here or "harm" in line or line.get("confirm", {}).get("state") != "confirmed":
            continue
        if line["oracle"].startswith(LABELS):
            append(ledger, finding_id, "measured", harm=[{"not_measured": LABEL_REASON}])
            continue
        servers.setdefault(json.dumps([line["config"], line["files"]], sort_keys=True), []).append(finding_id)
    if not servers:
        return
    session = Session(key, engine, where, device)
    prefix = harm.prompts(session.entry["name"], session.snapshot)
    for server, finding_ids in servers.items():
        saved, files = json.loads(server)
        config = Config(**{**saved, "args": tuple(saved["args"])})
        out = ROOT / "harm" / where / key / engine / folder(f"{config_id(config)}-{files}")
        judged = {
            finding_id: (now[finding_id]["oracle"], now[finding_id].get("tau", TAU)) for finding_id in finding_ids
        }
        settings = {
            finding_id: (
                now[finding_id].get("kind", ""),
                now[finding_id]["config"].get("value"),
                now[finding_id].get("request") or {},
            )
            for finding_id in finding_ids
            if now[finding_id]["oracle"].startswith("A-effect")
        }
        if (out / "harm.json").exists():
            payload = json.loads((out / "harm.json").read_text(encoding="utf-8"))
        else:
            payload = measure_harm(session, config, files, prefix, out, tasks, judged, settings)
        for finding_id in finding_ids:
            results, found = for_finding(payload, finding_id, judged[finding_id][0])
            append(ledger, finding_id, "measured", harm=results, scan=found)
            print(json.dumps({"model": key, "engine": engine, "finding": finding_id, "harm": results}), flush=True)


def run_measure(key: str, engine: str, where: str, device: str) -> None:
    out = ROOT / "default" / where / key / engine
    if not unfinished(out, out / "score.json"):
        return
    session = Session(key, engine, where, device)
    _, config = run_dir(key, engine, where, 0)
    prefix = harm.prompts(session.entry["name"], session.snapshot)
    # The same reference cache as the harm stage, so one model's SciFact reference is encoded once per root
    cache = ROOT / "harm" / "reference" / f"{key}-{harm.CONFIRMATORY}.npz"
    record: dict[str, Any] = {"model": key, "engine": engine, "where": where, "prompts": prefix}
    try:
        with session.open(engine, config, "hub") as served:
            encode = harm.engine_encode(engine, served, session.snapshot)
            tau = pair_tau(key, engine, where)
            record.update(harm.measure(harm.CONFIRMATORY, session.bench.encode, encode, prefix, out, cache, tau))
    except InputsRejected as error:
        record["not_measured"] = str(error)
    write_json(out / "score.json", {**record, "code": code_record()})
    print(json.dumps({k: record.get(k) for k in ("model", "engine", "reference", "served", "p")}), flush=True)


def for_finding(payload: dict[str, Any], finding_id: str, oracle: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    own = (payload.get("settings") or {}).get(finding_id)
    if own is not None and "not_measured" in own:
        return [own], {}
    survey = (own or {}).get("scan") or payload.get("scan") or {}
    found = {
        "rates": {task: row["findings"][finding_id] for task, row in (survey.get("tasks") or {}).items()},
        "chosen": (survey.get("chosen") or {}).get(finding_id),
    }
    # A server that dies or hangs has no retrieval score; its harm is how often real text sets it off
    if oracle.startswith("L"):
        return [], found
    if own is not None:
        return list(own.get("results") or []), found
    chosen = (found["chosen"] or {}).get("task")
    extra = [payload["scored"][chosen]] if chosen in payload.get("scored", {}) else []
    return list(payload.get("results") or []) + extra, found


def measure_harm(
    session: Session,
    config: Config,
    files: str,
    prefix: dict[str, str],
    out: Path,
    tasks: list[str],
    judged: dict[str, tuple[str, float]],
    settings: dict[str, tuple[str, str | None, dict[str, Any]]],
) -> dict[str, Any]:
    caches = ROOT / "harm" / "reference"
    plain = {finding_id: judged[finding_id] for finding_id in judged if finding_id not in settings}
    scored = [finding_id for finding_id, (oracle, _) in plain.items() if not oracle.startswith("L")]
    tau = min((plain[finding_id][1] for finding_id in scored), default=TAU)
    results: list[dict[str, Any]] = []
    survey: dict[str, Any] = {}
    picked: dict[str, Any] = {}
    own: dict[str, Any] = {}
    try:
        with session.open(session.engine, config, files) as served:
            encode = harm.engine_encode(session.engine, served, session.snapshot)

            def measure(
                task: str, reference: harm.Encode, label: str, limit: float, subsets=None, served_by=encode
            ) -> dict[str, Any]:
                where = out / label if label else out
                cache = caches / f"{session.key}-{label + '-' if label else ''}{task}.npz"
                return harm.measure(task, reference, served_by, prefix, where, cache, limit, subsets)

            if scored:
                results = [measure(task, session.bench.encode, "", tau) for task in tasks or [harm.CONFIRMATORY]]
            plans, dropped = scan.eligible(scan.languages(session.entry["name"])) if not tasks else ([], {})
            subsets = {plan.task: plan.subsets for plan in plans}
            wanted = scan.BOX_SAMPLE if session.where == "box" else scan.SMALL_SAMPLE
            # A task named on the command line is scored as asked; otherwise the scan picks where each flaw fires
            if plain and not tasks:
                survey = scan.scan(
                    plain, plans, prefix, session.bench.encode, encode, served.base_url, wanted, caches / session.key
                )
                survey["dropped"] = dropped
                for task in sorted({survey["chosen"][finding_id]["task"] for finding_id in scored} - {None}):
                    picked[task] = measure(task, session.bench.encode, "", tau, subsets[task])
            # A setting that changed nothing is scored against the reference that applies it, as the user asked
            for finding_id, (kind, value, request) in settings.items():
                reference, label = harm.setting_reference(session.twin, kind, value)
                limit = judged[finding_id][1]
                if reference is None:
                    own[finding_id] = {"not_measured": label}
                    continue
                label = folder(f"setting-{label}")
                asked = harm.engine_encode(session.engine, served, session.snapshot, request)
                if tasks:
                    own[finding_id] = {
                        "results": [measure(task, reference, label, limit, served_by=asked) for task in tasks]
                    }
                    continue
                part = scan.scan(
                    {finding_id: ("lengths" if kind == "normalisation" else "R", limit)},
                    plans,
                    prefix,
                    reference,
                    asked,
                    served.base_url,
                    wanted,
                    caches / session.key / label,
                )
                task = part["chosen"][finding_id]["task"]
                scored_task = [measure(task, reference, label, limit, subsets[task], asked)] if task else []
                own[finding_id] = {"scan": {**part, "dropped": dropped}, "results": scored_task}
    except InputsRejected as error:
        results = [{"not_measured": str(error)}]
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "prompts": prefix,
        "results": results,
        "scan": survey,
        "scored": picked,
        "settings": own,
        "code": code_record(),
    }
    write_json(out / "harm.json", payload)
    return payload
