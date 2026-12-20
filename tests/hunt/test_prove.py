from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Normalize, Transformer
from sentence_transformers.sentence_transformer.modules import Dense, Pooling
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    AutoTokenizer,
    MPNetConfig,
    MPNetModel,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2Model,
    RobertaConfig,
    RobertaModel,
)

from embedparity.core.engines import Served, startup_pairs
from embedparity.core.gate import TAU
from embedparity.hunt import __main__ as hunt_main
from embedparity.hunt import base as hunt_base
from embedparity.hunt import models as hunt_models
from embedparity.hunt.attack import client
from embedparity.hunt.attack.client import ROUTES, Route, embed_route
from embedparity.hunt.attack.flags import Config
from embedparity.hunt.attack.inputs import Probe
from embedparity.hunt.attack.mutate import parents, run_rounds
from embedparity.hunt.attack.passes import Target, alone, plan, run_all, sender
from embedparity.hunt.attack.paths import PathSpec, route_sender
from embedparity.hunt.attack.traces import search as search_traces
from embedparity.hunt.commands import prove as prove_command
from embedparity.hunt.judge import own_code
from embedparity.hunt.judge.declared import declaration, declared
from embedparity.hunt.judge.evaluate import evaluate, findings
from embedparity.hunt.judge.oracles import OracleResult, encoding, undispute
from embedparity.hunt.judge.own_reference import encode_floor
from embedparity.hunt.ledger import Finding, append, collect, collect_round, latest
from embedparity.hunt.models import count_values, cover, field_values, mentioned, pin_key
from embedparity.hunt.prove import bench as prove_bench
from embedparity.hunt.prove import harm, repro, sequence
from embedparity.hunt.prove.bench import Bench
from embedparity.hunt.prove.confirm import confirm
from embedparity.hunt.prove.imitate import Twin, explain, explain_lengths, find_truth
from embedparity.hunt.prove.localise import factors, localise
from embedparity.hunt.prove.shrink import shrink
from embedparity.hunt.triage import verify
from tests.conftest import WORDS, build_tiny_bert
from tests.hunt.test_fake_server import WIDTH, api_senders, base, probes, serve
from tests.hunt.test_paths import canned

TEXTS = ["alpha beta gamma", "delta query x y z", "claim doc", "gamma gamma alpha z", "passage : claim x", "beta"]


def decoder(directory: Path, is_causal: bool | None, mode: str = "lasttoken") -> Path:
    vocab = {token: i for i, token in enumerate(["[PAD]", "[UNK]", "[EOS]", *WORDS, *"abcdefgh"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A [EOS]", special_tokens=[("[EOS]", vocab["[EOS]"])]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]", model_max_length=32
    )
    torch.manual_seed(0)
    declared = {} if is_causal is None else {"is_causal": is_causal}
    config = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        initializer_range=0.5,
        **declared,
    )
    inner = directory / "inner"
    Qwen2Model(config).save_pretrained(inner)
    fast.save_pretrained(inner)
    transformer = Transformer(str(inner))
    SentenceTransformer(modules=[transformer, Pooling(16, mode), Normalize()], device="cpu").save(
        str(directory / "st")
    )
    return directory / "st"


def twin_of(directory: Path) -> tuple[Twin, list[list[int]]]:
    ids = [SentenceTransformer(str(directory), device="cpu").tokenizer(t)["input_ids"] for t in TEXTS]
    return Twin(directory, TEXTS[0], ids[0]), ids


def test_the_twin_is_the_reference_and_knows_its_direction(tmp_path: Path) -> None:
    for is_causal, reads_one_way in ((False, False), (True, True), (None, True)):
        snapshot = decoder(tmp_path / str(is_causal), is_causal)
        twin, ids = twin_of(snapshot)
        assert twin.plain["is_causal"] is reads_one_way
        expected = SentenceTransformer(str(snapshot), device="cpu").encode(TEXTS, batch_size=1)
        np.testing.assert_allclose(twin.encode(twin.plain, ids), expected, atol=1e-6)


def test_an_engine_that_reads_one_way_is_named_without_hints(tmp_path: Path) -> None:
    twin, ids = twin_of(decoder(tmp_path, False))
    served = twin.encode({**twin.plain, "is_causal": True}, ids)
    found = explain(twin, twin.plain, ids, served)
    assert found["status"] == "explained"
    assert found["cause"] == {"is_causal": [False, True]}
    # Nothing that needs no reload explains it, so the reloading changes come after all of those
    phases = [row["phase"] for row in found["tried"]]
    assert phases == sorted(phases) and phases[-1] == 2


def test_a_direction_the_config_leaves_out_is_found_from_the_models_own_vectors(tmp_path: Path) -> None:
    twin, ids = twin_of(decoder(tmp_path, None))
    own = twin.encode({**twin.plain, "is_causal": False}, ids)
    truth = find_truth(twin, ids, own)
    assert truth is not None and truth["is_causal"] is False
    # The engine reads the config, runs one way and also doubles the end token, as TEI did with Stella
    served = twin.encode({**twin.plain, "[EOS]": "twice"}, ids)
    assert explain(twin, truth, ids, served)["cause"] == {"is_causal": [False, True], "[EOS]": ["once", "twice"]}


@pytest.mark.parametrize("change", [{"pooling_mode": "mean"}, {"[EOS]": "dropped"}, {"max_length": 2}])
def test_each_single_change_is_named(change: dict, tmp_path: Path) -> None:
    twin, ids = twin_of(decoder(tmp_path, False))
    name, value = next(iter(change.items()))
    found = explain(twin, twin.plain, ids, twin.encode({**twin.plain, **change}, ids))
    assert found["cause"] == {name: [twin.plain[name], value]}, found["candidates"]


def test_an_encoder_pooled_the_wrong_way_is_named(tmp_path: Path) -> None:
    torch.manual_seed(0)
    inner = Transformer(str(build_tiny_bert(tmp_path / "inner", initializer_range=0.5)))
    tiny_model = SentenceTransformer(modules=[inner, Pooling(16, "mean"), Normalize()], device="cpu")
    tiny_model.save(str(tmp_path / "bert"))
    ids = [tiny_model.tokenizer(text)["input_ids"] for text in TEXTS]
    twin = Twin(tmp_path / "bert", TEXTS[0], ids[0])
    assert twin.plain["is_causal"] is False and twin.plain["pooling_mode"] == "mean"
    for change in ({"pooling_mode": "cls"}, {"is_causal": True}):
        name, value = next(iter(change.items()))
        served = twin.encode({**twin.plain, **change}, ids)
        assert explain(twin, twin.plain, ids, served)["cause"] == {name: [twin.plain[name], value]}


def test_a_model_with_no_left_to_right_form_is_never_asked_for_one(tmp_path: Path) -> None:
    torch.manual_seed(0)
    inner = build_tiny_bert(tmp_path / "inner")
    tokenizer = AutoTokenizer.from_pretrained(inner)
    config = MPNetConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        max_position_embeddings=40,
        initializer_range=0.5,
    )
    MPNetModel(config, add_pooling_layer=False).save_pretrained(inner)
    modules = [Transformer(str(inner)), Pooling(16, "mean"), Normalize()]
    SentenceTransformer(modules=modules, device="cpu").save(str(tmp_path / "mpnet"))
    ids = [list(tokenizer(text)["input_ids"]) for text in TEXTS]
    twin = Twin(tmp_path / "mpnet", TEXTS[0], ids[0])
    found = explain(twin, twin.plain, ids, twin.encode({**twin.plain, "pooling_mode": "cls"}, ids))
    assert found["cause"] == {"pooling_mode": ["mean", "cls"]}
    assert all("is_causal" not in row["change"] for row in found["tried"])
    assert twin.single_changes(twin.plain, 10, False, False, phase=2) == []
    assert find_truth(twin, ids, np.random.default_rng(0).standard_normal((len(ids), 16))) is None


def test_a_config_field_is_tried_with_the_values_real_models_give_it_and_only_after_the_cheap_changes(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    inner = Transformer(str(build_tiny_bert(tmp_path / "inner", initializer_range=0.5)))
    SentenceTransformer(modules=[inner, Pooling(16, "mean"), Normalize()], device="cpu").save(str(tmp_path / "bert"))
    ids = [list(inner.tokenizer(text)["input_ids"]) for text in TEXTS]
    seen = {
        "hidden_act": ["gelu", "relu", "gelu_new", "silu"],
        "layer_norm_eps": [1e-12, 1e-5],
        "model_type": ["roberta", "qwen3"],
        "vocab_size": [250002],
    }
    twin = Twin(tmp_path / "bert", TEXTS[0], ids[0], values=seen)
    assert twin.plain["hidden_act"] == "gelu"
    changes = twin.single_changes(twin.plain, 10, False, False, phase=2)
    offered = [s["hidden_act"] for s in changes if s["hidden_act"] != "gelu"]
    assert offered == ["relu", "gelu_new", "silu"]
    # RoBERTa's weights are BERT's by name and shape, so that load is tried; Qwen3 or another vocabulary cannot load
    # these weights, so they are never loaded at all
    assert sorted(s["model_type"] for s in changes if s["model_type"] != "bert") == ["roberta"]
    assert not [s for s in changes if s["vocab_size"] != twin.plain["vocab_size"]]
    # gelu_new moves this tiny model's vectors by less than tau, so the test takes an activation that shows
    found = explain(twin, twin.plain, ids, twin.encode({**twin.plain, "hidden_act": "relu"}, ids))
    assert found["cause"] == {"hidden_act": ["gelu", "relu"]}
    assert {row["phase"] for row in found["tried"]} == {1, 2}
    # Without values from real models no config field is changed, and the activation stays unexplained
    bare = Twin(tmp_path / "bert", TEXTS[0], ids[0])
    assert explain(bare, bare.plain, ids, twin.encode({**twin.plain, "hidden_act": "relu"}, ids))["cause"] is None


def test_the_lengths_tried_come_from_the_models_own_files(tmp_path: Path) -> None:
    twin, ids = twin_of(decoder(tmp_path, False))
    own = set()
    for name in ("config.json", "tokenizer_config.json", "sentence_bert_config.json"):
        path = tmp_path / "st" / name
        saved = json.loads(path.read_text()) if path.exists() else {}
        own |= {v for v in saved.values() if isinstance(v, int) and not isinstance(v, bool)}
    offered = {
        s["max_length"]
        for s in twin.single_changes(twin.plain, 6, False, False)
        if s["max_length"] != twin.plain["max_length"]
    }
    assert offered and offered <= own | {n - 1 for n in own} and all(n < 6 for n in offered)


def tiny_roberta(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    inner = build_tiny_bert(tmp_path / "inner")
    tokenizer = AutoTokenizer.from_pretrained(inner)
    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        max_position_embeddings=40,
        initializer_range=0.5,
        pad_token_id=tokenizer.pad_token_id,
    )
    RobertaModel(config, add_pooling_layer=False).save_pretrained(inner)
    modules = [Transformer(str(inner)), Pooling(16, "mean"), Normalize()]
    SentenceTransformer(modules=modules, device="cpu").save(str(tmp_path / "roberta"))
    return tmp_path / "roberta"


def test_positions_counted_past_a_padding_token_are_named(tmp_path: Path) -> None:
    directory = tiny_roberta(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    ids = [list(tokenizer(text)["input_ids"]) for text in [*TEXTS, "alpha [PAD] beta gamma"]]
    assert tokenizer.pad_token_id in ids[-1]
    twin = Twin(directory, TEXTS[0], ids[0])
    straight = tokenizer.pad_token_id + 1
    served = twin.encode({**twin.plain, "position_ids": straight}, ids)
    # Only the text that spells the padding token tells the two numberings apart
    np.testing.assert_allclose(served[:-1], twin.encode(twin.plain, ids)[:-1], atol=1e-6)
    assert explain(twin, twin.plain, ids, served)["cause"] == {"position_ids": ["the model's own", straight]}
    assert explain(twin, twin.plain, ids[:-1], served[:-1])["cause"] is None


def test_a_limit_is_offered_only_where_the_model_has_positions_for_it(tmp_path: Path) -> None:
    directory = tiny_roberta(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    # RoBERTa counts from the padding id plus one, so its table of 40 holds fewer than 40 tokens
    long = [tokenizer.cls_token_id, *[tokenizer.convert_tokens_to_ids("alpha")] * 50, tokenizer.sep_token_id]
    ids = [list(tokenizer(text)["input_ids"]) for text in TEXTS] + [long]
    twin = Twin(directory, TEXTS[0], ids[0])
    assert twin.own_first == tokenizer.pad_token_id + 1
    for settings in twin.single_changes(twin.plain, len(long), False, True):
        twin.encode(settings, [long])
    explain(twin, twin.plain, ids, twin.encode(twin.plain, ids))


def test_the_type_a_vector_was_normalised_in_is_read_from_its_lengths(tmp_path: Path) -> None:
    twin, _ = twin_of(decoder(tmp_path, False))
    ids = [twin.ids(" ".join(WORDS[j] for j in row)) for row in np.random.default_rng(0).integers(0, 12, (60, 9))]
    raw = torch.from_numpy(twin.encode(twin.unnormalised(twin.plain), ids))
    for dtype in ("float16", "bfloat16"):
        served = torch.nn.functional.normalize(raw.to(getattr(torch, dtype)), dim=-1).float().numpy()
        assert explain_lengths(twin, twin.plain, ids, served)["cause"] == {"Normalize.dtype": ["float32", dtype]}
    assert explain_lengths(twin, twin.plain, ids, twin.encode(twin.plain, ids))["cause"] is None
    assert explain_lengths(twin, twin.plain, ids, 1.5 * twin.encode(twin.plain, ids))["cause"] is None


def test_a_dropped_dense_layer_is_named_from_the_wrong_width(tmp_path: Path) -> None:
    torch.manual_seed(0)
    inner = Transformer(str(build_tiny_bert(tmp_path / "inner", initializer_range=0.5)))
    modules = [inner, Pooling(16, "mean"), Dense(16, 8)]
    SentenceTransformer(modules=modules, device="cpu").save(str(tmp_path / "dense"))
    ids = [list(inner.tokenizer(text)["input_ids"]) for text in TEXTS]
    twin = Twin(tmp_path / "dense", TEXTS[0], ids[0])
    served = twin.encode({**twin.plain, "Dense": "dropped"}, ids)
    assert served.shape[1] == 16 and twin.encode(twin.plain, ids).shape[1] == 8
    np.save(tmp_path / "served.npy", served)
    np.save(tmp_path / "served-status.npy", np.full(len(ids), 200))
    items = [Probe(str(i), "natural", text) for i, text in enumerate(TEXTS)]
    stand = replace(bench("clean", items), ref_ids=ids)
    session = SimpleNamespace(twin=twin, truth=twin.plain, snapshot=tmp_path / "dense")
    one = replace(finding("S7/served", [p.id for p in items]), source=str(tmp_path))
    assert one.oracle.split("/")[0] in prove_command.IMITABLE
    assert prove_command.imitate(session, stand, one)["cause"] == {"Dense": ["kept", "dropped"]}


def test_a_16_bit_row_is_charged_only_past_what_the_reference_itself_loses(tmp_path: Path) -> None:
    twin, ids = twin_of(decoder(tmp_path, False))
    ref = twin.encode(twin.plain, ids)
    served = twin.encode(twin.plain, ids, dtype="bfloat16")
    assert (served != ref).any() and twin.base[0].auto_model.dtype == torch.float32
    served[2] = twin.encode({**twin.plain, "pooling_mode": "mean"}, ids)[2]
    np.save(tmp_path / "served.npy", served)
    np.save(tmp_path / "served-status.npy", np.full(len(ids), 200))
    items = [Probe(str(i), "natural", text) for i, text in enumerate(TEXTS)]
    stand = replace(bench("clean", items), ref_ids=ids, ref=ref)
    session = SimpleNamespace(twin=twin, truth=twin.plain, engine="tei")
    config = Config("tei", ("--dtype", "bfloat16"), {}, "--dtype", "bfloat16")
    one = replace(finding("R", ["0", "2", "3"]), config=config, source=str(tmp_path))
    kept, losses = prove_command.beyond_rounding(session, stand, one)
    assert kept == ["2"] and losses[1][0] > 1e-3 > losses[1][1]


def test_vectors_no_change_explains_stay_unexplained(tmp_path: Path) -> None:
    twin, ids = twin_of(decoder(tmp_path, False))
    noise = np.random.default_rng(0).standard_normal((len(ids), 16)).astype(np.float32)
    assert explain(twin, twin.plain, ids, noise)["status"] == "unexplained"
    right = twin.encode(twin.plain, ids)
    assert explain(twin, twin.plain, ids, right)["cause"] is None


def bench(fault: str, items: list[Probe], paths: list[PathSpec] | None = None) -> Bench:
    @contextmanager
    def open_(engine: str, config: Config, files: str):
        with serve(fault) as url:
            yield Served(engine, url, "fake", {}, None, Path("unused"))

    ref = np.stack([base(p.text) for p in items])
    ids = [[1, 2]] * len(items)
    counts = [2] * len(items)

    def encode(texts):
        return np.stack([base(text) for text in texts])

    return Bench("tei", items, ref, ref, ids, counts, open_, encode, lambda text: [1, 2], paths or [])


def finding(oracle: str, failing: list[str], route: str = "/embed", path: str = "default:default") -> Finding:
    return Finding("tei", "m", "laptop", oracle, path, "f", Config("tei"), route, {}, "hub", tuple(failing), "")


def test_a_run_limit_shrinks_to_exactly_one_character_over_it() -> None:
    items = [*probes(), Probe("edge-long", "edge", "some words " + "q" * 2000 + " and more words")]
    stand, one = bench("repeat-run", items), finding("R", ["edge-long"])
    result = confirm(stand, [one])[one.id]
    assert result["state"] == "confirmed" and result["steady"] == ["edge-long"]
    with stand.open("tei", one.config, "hub") as served:
        small = shrink(stand, one, served, result["steady"])
    assert small["unit"] == "input" and small["text"] == "q" * 41, small["detail"]


@pytest.mark.parametrize(
    ("fault", "oracle", "unit"),
    [("batch", "S1", "batch"), ("order", "S2", "batch"), ("history", "S5", "history"), ("duplicate", "S6", None)],
)
def test_fake_faults_are_found_confirmed_and_shrunk(fault: str, oracle: str, unit: str, tmp_path: Path) -> None:
    items = probes()
    stand = bench(fault, items)
    with serve(fault) as url:
        results = run_all(sender(Target("tei", url, "tei", "fake")), items, tmp_path, api=api_senders(url))
    failing = findings(evaluate(results, items, stand.ref, stand.ref, WIDTH))[oracle]
    one = finding(oracle, failing)
    result = confirm(stand, [one])[one.id]
    assert result["state"] == "confirmed"
    with stand.open("tei", one.config, "hub") as served:
        small = shrink(stand, one, served, result["steady"])
    assert small["unit"] == unit, small
    if unit == "batch":
        assert len(small["neighbours"]) == 1
    if unit == "history":
        assert len(small["earlier"]) == 1


def test_an_ignored_setting_is_confirmed_and_needs_no_shrinking() -> None:
    # The fake server takes any setting and changes nothing
    ignored = Config("tei", ("--pooling", "cls"), {}, "--pooling", "cls")
    one = replace(finding("A-effect", ["--pooling"], path="setting:--pooling=cls"), config=ignored, kind="pooling")
    stand = bench("clean", probes())
    result = confirm(stand, [one])[one.id]
    assert result["state"] == "confirmed" and result["steady"] == ["--pooling"]
    with stand.open("tei", ignored, "hub") as served:
        assert shrink(stand, one, served, result["steady"])["unit"] is None


def test_a_concurrency_failure_shrinks_to_the_events_that_cause_it(tmp_path: Path) -> None:
    items, stand = probes(), bench("cancel", probes())
    with serve("cancel") as url:
        send = route_sender(url, ROUTES["tei"][0], "fake", {})
        solo = alone("alone", send, items, plan(items, 0)["alone"])
        np.save(tmp_path / "alone.npy", solo.vectors)
        search_traces(url, ROUTES["tei"][0], "fake", items, solo.vectors, tmp_path, {}, seeds=12, rounds=0)
    one = replace(finding("C", ["t"]), source=str(tmp_path))
    assert confirm(stand, [one])[one.id]["state"] == "confirmed"
    with stand.open("tei", one.config, "hub") as served:
        small = shrink(stand, one, served, ["t"])
    kinds = sorted(event["kind"] for event in small["events"])
    assert kinds == ["cancel", "send"], small


def model_files(folder: Path, config: dict, pooling: str = "pooling_mode_lasttoken") -> Path:
    (folder / "1_Pooling").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "1_Pooling" / "config.json").write_text(json.dumps({pooling: True}))
    (folder / "modules.json").write_text(json.dumps([{"type": "sentence_transformers.models.Normalize"}]))
    return folder


def test_a_model_is_read_for_what_it_declares_and_where(tmp_path: Path) -> None:
    in_config = declared(model_files(tmp_path / "gte", {"is_causal": False}))
    assert (in_config["direction"], in_config["direction_stated_in"]) == ("both ways", "config.json")
    stella = model_files(tmp_path / "stella", {}, "pooling_mode_mean_tokens")
    (stella / "modeling_qwen.py").write_text("def forward(self, is_causal: Optional[bool] = False):")
    only_code = declared(stella)
    assert (only_code["direction"], only_code["direction_stated_in"]) == ("both ways", "modeling_qwen.py")
    assert only_code["pooling"] == "mean" and only_code["normalise"]
    silent = declared(model_files(tmp_path / "bert", {}))
    assert silent["direction"] is None and silent["pooling"] == "last"


def test_an_engine_that_reports_another_pooling_than_the_model_fails() -> None:
    says = {"pooling": "mean"}
    tei = {"info": {"model_type": {"embedding": {"pooling": "cls"}}}}
    assert declaration(says, tei).failing == ("pooling",)
    assert declaration(says, {"config": {"pooling_type": "MEAN"}}).failing == ()
    assert "not_reported" in declaration(says, {"model_info": {}}).detail


def test_last_digit_noise_is_not_charged_to_the_encoding() -> None:
    rng, ids = np.random.default_rng(0), [str(i) for i in range(50)]
    first = np.stack([base(i) for i in ids]).astype(np.float32)
    jitter = [first + rng.uniform(-3e-8, 3e-8, first.shape).astype(np.float32) for _ in range(2)]
    assert encoding(first, jitter[0], jitter[1], ids).failing == ()
    # An exact engine is still held to the last bit, and a noisy one to ten times its own noise
    assert encoding(first, jitter[0], first, ids).failing != ()
    assert len(encoding(first, np.round(first, 3), jitter[1], ids).failing) == 50


def test_findings_on_one_server_share_one_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[str]] = []
    real = prove_bench.replay

    def counted(bench_, finding_, served, names, chosen):
        asked.append(sorted(names))
        return real(bench_, finding_, served, names, chosen)

    monkeypatch.setattr(prove_bench, "replay", counted)
    items = probes()
    ids = [p.id for p in items if p.text.startswith("natural 5")]
    together = [finding("R", ids), finding("S7/served", ids), finding("S1", ids)]
    states = {one.oracle: confirm(bench("reference", items), together)[one.id]["state"] for one in together[:1]}
    assert states == {"R": "confirmed"}
    # Three findings, three attempts: one replay of the union each time, not one per finding
    assert asked == [["alone", "served", "shuffled"]] * 3


def test_a_clean_engine_confirms_nothing() -> None:
    one = finding("R", ["natural-01", "natural-02"])
    assert confirm(bench("clean", probes()), [one])[one.id]["state"] == "not seen again"


def test_localise_names_the_route_that_separates_pass_from_fail() -> None:
    specs = [PathSpec("default", "default", Config("tei"), ROUTES["tei"][0])]
    specs.append(PathSpec("route", "/v1/embeddings", Config("tei"), ROUTES["tei"][1]))
    one = finding("R", ["natural-01"], "/v1/embeddings", "route:/v1/embeddings")
    found = localise(bench("route", probes(), specs), {one.id: (one, "natural 1 words")})[one.id]
    assert [row["fails"] for row in found["table"]] == [False, True]
    assert found["separates"] == ["route=/v1/embeddings"]


def test_no_factor_is_named_when_every_path_fails() -> None:
    row = {"engine": "sglang", "route": "/encode", "setting": "default", "files": "hub", "fails": True}
    assert factors([row, {**row, "route": "/v1/embeddings"}]) == []


def write_runs(root: Path) -> None:
    where = root / "runs" / "laptop" / "m" / "tei"
    for name, config, found in (
        ("default", Config("tei"), {"R": ["edge-tab", "natural-01"], "E": ["natural-01"]}),
        (
            "dtype=float16",
            Config("tei", ("--dtype", "float16"), {}, "--dtype", "float16"),
            {"R": ["natural-01", "b-2"]},
        ),
    ):
        (where / name).mkdir(parents=True)
        record = {"config": asdict(config), "status": "ok", "findings": found}
        (where / name / "run.json").write_text(json.dumps(record))
    applied = root / "applied" / "laptop" / "m" / "tei"
    applied.mkdir(parents=True)
    found = {"A-effect/pooling:--pooling=cls": ["--pooling"], "A-effect/normalisation:normalize=off": ["normalize"]}
    (applied / "run.json").write_text(json.dumps({"findings": found}))


def test_the_ledger_groups_charges_the_default_once_and_dismisses_disputed_inputs(tmp_path: Path) -> None:
    write_runs(tmp_path)
    families = {"edge-tab": "edge", "natural-01": "natural", "b-2": "natural"}
    kept, dismissed = collect("m", "tei", "laptop", families, {"edge-tab"}, tmp_path)
    assert {(f.oracle, f.path, f.failing) for f in kept} == {
        ("R", "default:default", ("natural-01",)),
        ("E", "default:default", ("natural-01",)),
        ("R", "setting:--dtype=float16", ("b-2",)),
        ("A-effect", "setting:--pooling=cls", ("--pooling",)),
        ("A-effect", "setting:normalize=off", ("normalize",)),
    }
    assert [(f.oracle, f.failing) for f in dismissed] == [("R", ("edge-tab",))]
    pooling = next(f for f in kept if f.path == "setting:--pooling=cls")
    assert pooling.config.args == ("--pooling", "cls") and pooling.kind == "pooling"
    assert next(f for f in kept if f.path == "setting:normalize=off").request == {"normalize": False}


def test_the_same_noise_under_another_setting_is_one_finding(tmp_path: Path) -> None:
    where = tmp_path / "runs" / "laptop" / "m" / "tei"
    workers = Config("tei", ("--w", "1"), {}, "--w", "1")
    for name, config, ids in (("default", Config("tei"), ["a"]), ("w=1", workers, ["b", "c"])):
        (where / name).mkdir(parents=True)
        record = {"config": asdict(config), "status": "ok", "findings": {"E": ids, "S1": ids}}
        (where / name / "run.json").write_text(json.dumps(record))
    kept, _ = collect("m", "tei", "laptop", {}, set(), tmp_path)
    # S1 fails on given inputs, so other inputs are another finding; E fails on whichever were sent
    assert {(f.oracle, f.path) for f in kept} == {
        ("E", "default:default"),
        ("S1", "default:default"),
        ("S1", "setting:--w=1"),
    }


def test_wrong_lengths_are_one_finding_per_type_not_one_per_path(tmp_path: Path) -> None:
    runs, paths = (tmp_path / kind / "box" / "m" / "sglang" for kind in ("runs", "paths"))
    (runs / "default").mkdir(parents=True)
    paths.mkdir(parents=True)
    found = {"config": asdict(Config("sglang")), "status": "ok", "findings": {"N": ["a", "b"]}}
    (runs / "default" / "run.json").write_text(json.dumps(found))
    route, half = ROUTES["sglang"][0], Config("sglang", ("--dtype", "bfloat16"), {}, "--dtype", "bfloat16")
    switch = Config("sglang", ("--disable-radix-cache",), {}, "--disable-radix-cache", "on")
    specs = [PathSpec("precision", "--dtype=bfloat16", half, route), PathSpec("switch", "radix", switch, route)]
    (paths / "paths.json").write_text(json.dumps({"paths": [asdict(spec) for spec in specs]}))
    fails = {"N/precision:--dtype=bfloat16": ["a", "c"], "N/switch:radix": ["b", "d"], "R/switch:radix": ["a", "d"]}
    (paths / "run.json").write_text(json.dumps({"findings": fails}))
    kept, _ = collect("m", "sglang", "box", {}, set(), tmp_path)
    assert {(f.oracle, f.path, f.failing) for f in kept} == {
        ("N", "default:default", ("a", "b")),
        ("N", "precision:--dtype=bfloat16", ("a", "c")),
        ("R", "switch:radix", ("a", "d")),
    }


def test_a_precision_finding_is_replayed_at_the_limit_it_was_found_with(tmp_path: Path) -> None:
    folder = tmp_path / "paths" / "box" / "m" / "sglang"
    folder.mkdir(parents=True)
    key = "precision:--dtype=bfloat16"
    config = Config("sglang", ("--dtype", "bfloat16"), {}, "--dtype", "bfloat16")
    spec = PathSpec("precision", "--dtype=bfloat16", config, ROUTES["sglang"][0])
    (folder / "paths.json").write_text(json.dumps({"paths": [asdict(spec)]}))
    record = {
        "findings": {f"R/{key}": ["a"], f"N/{key}": ["a", "b"]},
        "oracles": {f"R/{key}": {"detail": {"tau": 0.5}}},
    }
    (folder / "run.json").write_text(json.dumps(record))
    kept, _ = collect("m", "sglang", "box", {"a": "natural", "b": "edge"}, set(), tmp_path)
    # Wrong lengths are one finding for the whole path; R keeps the limit its path was judged with
    assert [(f.oracle, f.family, f.failing, f.tau) for f in kept] == [
        ("R", "natural", ("a",), 0.5),
        ("N", "", ("a", "b"), TAU),
    ]
    items = probes()
    stand, strict = bench("repeat-run", [*items, Probe("edge-long", "edge", "q" * 2000)]), finding("R", ["edge-long"])
    with stand.open("tei", strict.config, "hub") as served:
        chosen = [stand.index["edge-long"]]
        assert prove_bench.recheck(stand, strict, served, chosen) == ["edge-long"]
        assert prove_bench.recheck(stand, replace(strict, tau=-1.0), served, chosen) == []
        assert prove_bench.fails_alone(stand, replace(strict, tau=-1.0), served, "q" * 2000) is False


def test_one_wrong_width_is_one_finding_however_many_passes_show_it(tmp_path: Path) -> None:
    where = tmp_path / "runs" / "laptop" / "m" / "tei" / "default"
    where.mkdir(parents=True)
    found = {"S7/served": ["a", "b"], "S7/alone": ["a", "b", "c"], "S7/repeat": ["a", "b"], "S7/dimensions": ["a"]}
    (where / "run.json").write_text(json.dumps({"config": asdict(Config("tei")), "status": "ok", "findings": found}))
    kept, _ = collect("m", "tei", "laptop", {}, set(), tmp_path)
    assert [(f.oracle, f.failing) for f in kept] == [
        ("S7/served", ("a", "b")),
        ("S7/alone", ("c",)),
        ("S7/dimensions", ("a",)),
    ]


def test_a_fault_only_the_search_reaches_is_proven_too(tiny_model_dir: Path, tmp_path: Path) -> None:
    items = probes()
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_model_dir))

    def reference(texts):
        rows = np.stack([base(t) for t in texts])
        return rows, rows

    with serve("tab") as url:
        send = sender(Target("tei", url, "tei", "fake"))
        ref = np.stack([base(p.text) for p in items])
        oracles = evaluate(run_all(send, items, tmp_path / "main"), items, ref, ref, WIDTH)
        assert findings(oracles) == {}
        natural = [p.text for p in items if p.family == "natural"]
        run_rounds(send, items, oracles, reference, WIDTH, tokenizer, natural, tmp_path, rounds=1)
    kept, _ = collect_round(tmp_path / "round-1", "m", "tei", "laptop", set())
    one = next(f for f in kept if f.oracle == "R")
    assert one.path == "default:default round-1" and one.family == "mutant"
    saved = json.loads((tmp_path / "round-1" / "mutants.json").read_text(encoding="utf-8"))
    stand = bench("tab", [Probe(p["id"], p["family"], p["text"], p["meta"]) for p in saved])
    result = confirm(stand, [one])[one.id]
    assert result["state"] == "confirmed"
    with stand.open("tei", one.config, "hub") as served:
        assert shrink(stand, one, served, result["steady"])["text"] == "\t"


def test_the_ledger_keeps_every_line_and_folds_to_the_latest_state(tmp_path: Path) -> None:
    path, one = tmp_path / "ledger.jsonl", finding("R", ["x"])
    append(path, one.id, "found", **asdict(one))
    append(path, one.id, "confirmed", confirm={"state": "confirmed"})
    assert len(path.read_text().splitlines()) == 2
    folded = latest(path)[one.id]
    assert folded["state"] == "confirmed" and folded["path"] == "default:default"


def test_disputed_inputs_leave_reference_oracles_only() -> None:
    result = OracleResult("R", ("a", "b"), np.zeros(2), {}, ("a", "b"))
    out = undispute({"R": result, "S1": result, "R/route:/x": result}, {"a"})
    assert out["R"].failing == ("b",) and out["R"].detail == {"disputed": ["a"]}
    assert out["S1"].failing == ("a", "b") and out["R/route:/x"].failing == ("b",)


def test_the_new_routes_read_their_own_reply_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    row = [0.6, 0.8]
    for route, payload in (
        (Route("vllm", "/v2/embed"), {"embeddings": {"float": [row, row]}}),
        (Route("vllm", "/pooling"), {"data": [{"index": 1, "data": row}, {"index": 0, "data": row}]}),
        (Route("sglang", "/encode"), [{"embedding": row, "meta_info": {}}, {"embedding": row, "meta_info": {}}]),
    ):
        sent = canned(monkeypatch, [(200, payload)])
        reply = embed_route("http://x", route, "m", ["a", "b"])
        assert reply.status == 200 and reply.vectors.tolist() == [row, row], route
        assert ["a", "b"] in sent[0]["body"].values()
    assert all(engine in client.ROUTES for engine in ("tei", "vllm", "sglang", "ollama", "llamacpp"))


def test_vllm_settings_are_read_from_its_startup_line() -> None:
    line = "with config: model='org/m', dtype=torch.float16, max_seq_len=512, pooler_config=P(pooling_type='CLS'), x=1"
    pairs = startup_pairs([line])
    assert pairs["dtype"] == "torch.float16" and pairs["pooling_type"] == "CLS" and pairs["max_seq_len"] == "512"


def test_reproduction_scripts_judge_saved_replies(tmp_path: Path) -> None:
    entry = {"name": "org/m", "revision": "r"}
    cases = [
        ("setting", [[[1.0, 0.0]], [[1.0, 0.0]]], 0, True),
        ("setting", [[[1.0, 0.0]], [[0.0, 1.0]]], 0, False),
        ("batch", [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]]], 1, True),
        ("batch", [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]]], 0, False),
    ]
    for number, (kind, replies, position, shown) in enumerate(cases):
        out = tmp_path / str(number)
        repro.write(out, kind, [(["true"], "http://x/embed", [{"inputs": ["a"]}])], ["a"], entry, 0.9999, False, None,
                    position)  # fmt: skip
        for index, reply in enumerate(replies):
            (out / f"reply-{index}.json").write_text(json.dumps(reply))
        done = subprocess.run([sys.executable, str(out / "check.py")], capture_output=True, text=True)
        assert (done.returncode == 0) == shown, done.stdout + done.stderr
        assert subprocess.run(["bash", "-n", str(out / "repro.sh")]).returncode == 0


def test_a_fault_that_needs_everything_sent_before_is_replayed_shrunk_and_shown(tmp_path: Path) -> None:
    items = probes()
    faulty, sound = bench("evicted", items), bench("clean", items)
    # Only the server started with the switch is at fault
    stand = replace(faulty, open=lambda *args: (faulty if args[1].changed else sound).open(*args))
    (tmp_path / "default_default").mkdir()
    for name in ("served", "alone"):
        np.save(tmp_path / "default_default" / f"{name}.npy", stand.ref)
    switch = Config("tei", ("--keep", "on"), {}, "--keep", "on")
    one = replace(finding("P/alone", ["natural-03", "edge-zero"]), path="switch:--keep=on", config=switch)
    one = replace(one, source=str(tmp_path / "switch_keep"))
    assert sequence.depends_on_history(one) and not sequence.depends_on_history(finding("R", ["natural-03"]))
    # A fresh server has nothing to evict, so the plain replay cannot see this fault
    assert confirm(stand, [one])[one.id]["state"] == "not seen again"
    result = sequence.confirm_sequence(stand, [one])[one.id]
    assert result["state"] == "confirmed" and {"natural-03", "edge-zero"} <= set(result["steady"])
    assert not any(pid.startswith("prefix") for pid in result["steady"])
    clean = sound
    assert sequence.confirm_sequence(clean, [one])[one.id]["state"] == "not seen again"
    small = sequence.shrink_sequence(stand, one)
    assert small["unit"] == "sequence" and 24 <= len(small["texts"]) < len(items), len(small["texts"])
    assert sequence.shrink_sequence(clean, one)["unit"] is None
    for fault, code in (("evicted", 0), ("clean", 1)):
        out = tmp_path / fault
        with serve(fault) as url:
            body = {"inputs": ["x"], "truncate": True}
            sequence.write(out, [], url + "/embed", body, "inputs", small, TAU)
            subprocess.run([sys.executable, str(out / "send.py")], check=True)
        done = subprocess.run([sys.executable, str(out / "check.py")], capture_output=True, text=True)
        assert done.returncode == code and ("NOT SHOWN" in done.stdout) == bool(code), done.stdout + done.stderr


def test_a_wrong_length_shrinks_and_its_script_shows_it(tmp_path: Path) -> None:
    items = probes()
    stand = bench("length", items)
    one = finding("N", [p.id for p in items])
    with stand.open("tei", one.config, "hub") as served:
        small = shrink(stand, one, served, [items[0].id])
        assert small["unit"] == "input" and small["characters"] == 1
    with bench("clean", items).open("tei", one.config, "hub") as served:
        assert prove_bench.fails_alone(stand, one, served, "any text") is False
    fake = tmp_path / "sentence_transformers.py"
    fake.write_text(
        "import numpy as np\n\n\nclass SentenceTransformer:\n"
        "    def __init__(self, *args, **kwargs):\n        pass\n\n"
        "    def encode(self, texts, prompt):\n        return np.tile([0.6, 0.8], (len(texts), 1))\n"
    )
    entry = {"name": "org/m", "revision": "r"}
    repro.write(tmp_path / "out", "length", [], ["x"], entry, TAU, False)
    check = [sys.executable, str(tmp_path / "out" / "check.py")]
    for reply, code in (([[0.6018, 0.8024]], 0), ([[0.6, 0.8]], 1)):
        (tmp_path / "out" / "reply-0.json").write_text(json.dumps(reply))
        done = subprocess.run(check, capture_output=True, text=True, env={"PYTHONPATH": str(tmp_path)})
        assert done.returncode == code, done.stdout + done.stderr


def test_a_refused_request_shows_nothing_and_an_empty_vector_is_a_wrong_one(tmp_path: Path) -> None:
    entry = {"name": "org/m", "revision": "r"}
    steps = [(["true"], "http://x/embed", [{"inputs": ["a"]}])]
    repro.write(tmp_path, "setting", steps, ["a"], entry, 0.9999, False)
    (tmp_path / "reply-0.json").write_text(json.dumps({"error": {"code": 400, "message": "too long"}}))
    refused = subprocess.run([sys.executable, str(tmp_path / "check.py")], capture_output=True, text=True)
    assert refused.returncode == 1 and "refused the request" in refused.stderr
    # The reference side is stood in for, so the check runs without a model
    (tmp_path / "sentence_transformers.py").write_text(
        "import numpy as np\n\n\nclass SentenceTransformer:\n"
        "    def __init__(self, *args, **kwargs):\n        pass\n\n"
        "    def encode(self, texts, prompt):\n        return np.ones((len(texts), 2))\n"
    )
    repro.write(tmp_path, "reference", steps, [""], entry, 0.9999, False)
    (tmp_path / "reply-0.json").write_text(json.dumps({"embedding": []}))
    empty = subprocess.run([sys.executable, str(tmp_path / "check.py")], capture_output=True, text=True)
    assert empty.returncode == 0 and "width served: 0 expected: 2" in empty.stdout, empty.stderr


def test_the_reproduction_repeats_the_served_container_and_hides_local_paths() -> None:
    cache = str(repro.engines.DATA)
    first = ["run", "-d", "--name", "a", "-p", "127.0.0.1:5:8080", "-v", f"{cache}/llamacpp:/models:ro", "img", "x y"]
    convert = ["run", "--rm", "-v", f"{cache}/llamacpp:/out", "convert"]
    lines = repro.server_lines("llamacpp", [convert, first, [*first, "-ub"]], "http://127.0.0.1:5", None)
    assert len([line for line in lines if line.startswith("docker run -d")]) == 1 and "-ub" in lines[1]
    assert cache not in "\n".join(lines) and '"$CACHE/llamacpp:/models:ro"' in lines[1] and "'x y'" in lines[1]


def rows(*titles: str) -> list[dict]:
    return [
        {"number": i, "title": t, "state": "open", "createdAt": "2026-01-01", "url": f"u/{i}", "body": ""}
        for i, t in enumerate(titles, 1)
    ]


def test_the_filter_needs_a_working_control_and_ranks_by_the_findings_own_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("embedparity.hunt.triage.tracker.PAUSE_S", 0)
    monkeypatch.setattr(verify, "PAUSE_S", 0)
    cause = {"cause": {"is_causal": [False, True]}}
    record = {**asdict(finding("R", ["x"])), "imitate": cause}
    with pytest.raises(RuntimeError, match="control"):
        verify.verify(record, "Qwen2ForCausalLM", "org/gte", lambda args: [], lambda *_: [])
    asked: list[str] = []

    def run(args):
        asked.append(" ".join(args[2 : args.index("--repo")]))
        return rows("docs typo", "is_causal ignored for Qwen2")

    result = verify.verify(record, "Qwen2ForCausalLM", "org/gte", run, lambda *_: [])
    assert "is_causal" in asked and asked[0] == "embedding" and "True" not in asked
    assert result["candidates"][0]["title"] == "is_causal ignored for Qwen2"


def test_a_fault_named_in_one_review_comment_outranks_long_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("embedparity.hunt.triage.tracker.PAUSE_S", 0)
    monkeypatch.setattr(verify, "PAUSE_S", 0)
    switch = Config("sglang", (), {}, "--enable-hierarchical-cache", "on")
    record = {**asdict(finding("P/alone", ["x"])), "engine": "sglang", "config": asdict(switch)}
    # The tracker issue holds every word, but never two of them together
    scattered = "cache roadmap\n\nhierarchical layout\n\nembedding models\n\nenable more backends\n\ndifferent results"
    found = [
        {"number": 1, "title": "Roadmap", "body": scattered, "state": "open", "createdAt": "2026-01-01", "url": "u"},
        {
            "number": 2,
            "title": "Speed up loads",
            "body": "faster",
            "state": "open",
            "createdAt": "2026-01-01",
            "url": "u",
        },
    ]
    # A real search returns dozens of unrelated reports, which is what makes a word rare or common
    others = ("tokenizer crash", "docs typo", "slow startup", "rocm build", "lint", "flaky test")
    for number, title in enumerate(others, start=3):
        found.append({"number": number, "title": title, "body": "", "state": "open", "createdAt": "x", "url": "u"})
    said = {
        2: [{"user": {"login": "r"}, "created_at": "t", "body": "enable-hierarchical-cache breaks embedding here"}],
        3: [{"user": None, "created_at": "t", "body": "from a deleted account"}],
    }
    asked = []

    def read(repo, number, kind):
        asked.append((number, kind))
        return said.get(number, []) if kind == "prs" else []

    result = verify.verify(record, None, "org/m", lambda args: found if args[1] == "prs" else [], read)
    assert (2, "prs") in asked and result["candidates"][0]["number"] == 2
    assert "breaks embedding" in result["candidates"][0]["passage"]


def test_comments_on_lines_of_code_are_read_for_pull_requests_only(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    monkeypatch.setattr(verify, "_gh", lambda args: asked.append(args[1]) or [])
    verify.comments("org/repo", 7, "prs")
    verify.comments("org/repo", 8, "issues")
    assert [path.split("?")[0] for path in asked] == [
        "repos/org/repo/issues/7/comments",
        "repos/org/repo/pulls/7/comments",
        "repos/org/repo/issues/8/comments",
    ]


def test_the_second_opinion_never_batches_what_would_not_fit() -> None:
    lengths, asked = [0, 3, 512, 513, 4096, 4097, 32768], []

    def encode(texts, batch):
        asked.append((texts, batch))
        return np.full((len(texts), 2), batch, dtype=np.float32)

    out = encode_floor(encode, [str(n) for n in lengths], lengths, np.zeros((7, 2), dtype=np.float32))
    assert asked == [(["0", "3", "512"], 32), (["513", "4096"], 4)]
    assert out[:, 0].tolist() == [32, 32, 32, 4, 4, 0, 0]


def test_a_half_finished_stage_is_kept_aside_and_run_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hunt_base, "ROOT", tmp_path)
    stage = tmp_path / "paths" / "laptop" / "m" / "tei"
    assert hunt_base.unfinished(stage, stage / "run.json")
    stage.mkdir(parents=True)
    (stage / "served.npy").write_text("half")
    assert hunt_base.unfinished(stage, stage / "run.json")
    assert not stage.exists()
    kept = list((tmp_path / "interrupted").glob("*/paths/laptop/m/tei/served.npy"))
    assert [path.read_text() for path in kept] == ["half"]
    stage.mkdir(parents=True)
    (stage / "run.json").write_text("{}")
    assert not hunt_base.unfinished(stage, stage / "run.json") and stage.exists()


@pytest.mark.parametrize(
    ("where", "on_box", "searched"), [("laptop", False, True), ("box", True, False), ("laptop", True, False)]
)
def test_only_the_laptop_searches_trackers_and_both_measure_harm(
    where: str, on_box: bool, searched: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    if on_box:
        monkeypatch.setenv(hunt_main.ON_BOX, "1")
    else:
        monkeypatch.delenv(hunt_main.ON_BOX, raising=False)
    default = Path("results/hunt/runs") / where / "m" / "sglang" / "default"
    default.mkdir(parents=True)
    (default / "run.json").write_text(json.dumps({"status": "ok"}))
    calls = []
    for name in ("make_inputs", "make_reference", "read_help", "make_flags", "run", "run_mutation", "run_paths",
                 "run_applied", "run_traces", "run_prove", "run_verify", "run_harm", "show"):  # fmt: skip
        monkeypatch.setattr(hunt_main, name, lambda *args, name=name: calls.append(name))
    hunt_main.run_auto("m", "sglang", where, "cpu", ["SciFact"])
    assert ("run_verify" in calls) is searched
    assert calls[-2:] == ["run_harm", "show"]


def test_measure_scores_only_a_default_server_that_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    default = Path("results/hunt/runs/box/m/llamacpp/default")
    default.mkdir(parents=True)
    calls = []
    for name in ("make_inputs", "make_reference", "read_help", "make_flags", "run", "run_measure", "run_mutation"):
        monkeypatch.setattr(hunt_main, name, lambda *args, name=name: calls.append(name))
    for status, scored in (("config rejected", False), ("ok", True)):
        (default / "run.json").write_text(json.dumps({"status": status}))
        calls.clear()
        hunt_main.main(["measure", "m", "llamacpp", "box", "--device", "cuda"])
        assert ("run_measure" in calls) is scored and "run_mutation" not in calls and "run" not in calls


def test_a_server_that_kept_dying_skips_the_stages_that_need_vectors_and_its_losses_are_proven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    default = Path("results/hunt/runs/laptop/m/sglang/default")
    default.mkdir(parents=True)
    (default / "run.json").write_text(json.dumps({"status": "unstable"}))
    calls = []
    for name in ("make_inputs", "make_reference", "read_help", "make_flags", "run", "run_mutation", "run_paths",
                 "run_applied", "run_traces", "run_prove", "run_verify", "run_harm", "show"):  # fmt: skip
        monkeypatch.setattr(hunt_main, name, lambda *args, name=name: calls.append(name))
    hunt_main.run_auto("m", "sglang", "laptop", "cpu", ["SciFact"])
    assert not {"run_mutation", "run_paths", "run_applied", "run_traces"} & set(calls)
    assert {"run_prove", "run_verify"} <= set(calls)
    (default / "run.json").write_text(json.dumps({"status": "config rejected"}))
    calls.clear()
    hunt_main.run_auto("m", "sglang", "laptop", "cpu", ["SciFact"])
    assert "run_prove" not in calls


def test_a_wrong_length_costs_nothing_by_cosine_and_is_measured_by_dot_product(tiny_scifact, tmp_path: Path) -> None:
    def right(texts):
        rows = np.abs(np.stack([base(text) for text in texts]))
        return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)

    def stretched(texts):
        # One document is far too long, so a dot product puts it first for every query
        return right(texts) * np.asarray([[50.0 if "delta" in text else 1.0] for text in texts], dtype=np.float32)

    none = {"query": "", "document": ""}
    result = harm.measure("SciFact", right, stretched, none, tmp_path / "a", tmp_path / "ref.npz")
    assert result["mean_change"] == 0 and result["wrong_texts"] == 0
    assert result["dot_product"]["mean_change"] < 0 and result["dot_product"]["lengths"][1] > 49
    # Cosine lost nothing here, so all of the dot product's loss is the lengths'
    alone = result["dot_product"]["lengths_alone"]
    assert alone["mean_change"] == result["dot_product"]["mean_change"] and alone["queries_changed"] > 0

    def turned(texts):
        # The first document also points elsewhere, which costs cosine as well
        rows = stretched(texts)
        return np.stack([-row if text == "alpha" else row for text, row in zip(texts, rows, strict=True)])

    both = harm.measure("SciFact", right, turned, none, tmp_path / "d", tmp_path / "ref.npz")
    dot = both["dot_product"]
    alone = dot["lengths_alone"]["mean_change"]
    # The loss against the reference is the cosine's loss plus the lengths' own, and only the second is charged to them
    assert both["mean_change"] < 0 and abs(dot["mean_change"] - (both["mean_change"] + alone)) < 1e-9
    assert abs(alone - (dot["served"] - both["served"])) < 1e-4
    assert "dot_product" not in harm.measure("SciFact", right, right, none, tmp_path / "b", tmp_path / "ref.npz")
    # An engine that returns raw vectors never promised unit length
    raw = harm.measure("SciFact", right, lambda texts: 20 * right(texts), none, tmp_path / "c", tmp_path / "ref.npz")
    assert "dot_product" not in raw


def test_a_model_mteb_does_not_list_keeps_its_own_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = {"query": "task: search result | query: ", "document": "title: none | text: "}
    (tmp_path / "config_sentence_transformers.json").write_text(json.dumps({"prompts": prompts}))

    def unknown(name):
        raise KeyError(f"Model {name!r} not found in MTEB registry.")

    monkeypatch.setattr(harm.mteb, "get_model_meta", unknown)
    assert harm.prompts("someone/mirror", tmp_path) == prompts


def test_the_search_never_starts_from_a_very_long_text() -> None:
    items = [Probe("long", "length", "x" * 4001), Probe("short", "natural", "y")]
    result = OracleResult("R", (), np.asarray([0.99, 0.999]), {}, ("long", "short"))
    assert [p.id for p in parents(items, {"R": result})] == ["short"]


def test_a_model_that_ships_code_runs_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"auto_map": {"AutoModel": "modeling_x.Model"}, "transformers_version": "4.39.3"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert own_code.ships_code(tmp_path) and own_code.transformers_version(tmp_path) == "4.41.2"
    monkeypatch.setattr(own_code, "image", lambda version, gpu: f"own:{version}")
    command = own_code.container(tmp_path, tmp_path / "work", ("--memory", "8g"), False, {})
    assert command[command.index("--network") + 1] == "none" and command[-1] == "own:4.41.2"
    assert f"{tmp_path}:/model:ro" in command and "--user" in command


def test_a_development_build_installs_its_release(tmp_path: Path) -> None:
    for written, wanted in (("5.3.0.dev0", "5.3.0"), ("4.48.0", "4.48.0"), ("4.39.3", "4.41.2"), ("", "4.41.2")):
        (tmp_path / "config.json").write_text(json.dumps({"transformers_version": written}))
        assert own_code.transformers_version(tmp_path) == wanted


def test_code_kept_in_another_repository_is_copied_in_at_its_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "local" / "m-without-exports"
    model.mkdir(parents=True)
    auto = {"AutoConfig": "org/code--configuration_x.XConfig", "AutoModel": "org/code--modeling_x.XModel"}
    (model / "config.json").write_text(json.dumps({"auto_map": auto, "model_type": "x"}))
    (model / "model.safetensors").write_bytes(b"weights")
    hub = tmp_path / "hub"
    hub.mkdir()
    for name in ("configuration_x.py", "modeling_x.py"):
        (hub / name).write_text(f"# {name}")
    asked = []

    class Api:
        def list_repo_files(self, repo: str, revision: str) -> list[str]:
            asked.append((repo, revision))
            return ["README.md", "configuration_x.py", "modeling_x.py", "sub/other.py"]

    monkeypatch.setattr(own_code, "HfApi", Api)
    monkeypatch.setattr(own_code, "hf_hub_download", lambda repo, name, revision: str(hub / name))
    with pytest.raises(ValueError, match="no pinned revision"):
        own_code.with_code(model, {})
    copy = own_code.with_code(model, {"org/code": "abc"})
    assert copy == model.with_name("m-without-exports-with-code") and asked == [("org/code", "abc")]
    assert sorted(f.name for f in copy.iterdir()) == [
        "config.json",
        "configuration_x.py",
        "model.safetensors",
        "modeling_x.py",
    ]
    rewritten = json.loads((copy / "config.json").read_text())["auto_map"]
    assert rewritten == {"AutoConfig": "configuration_x.XConfig", "AutoModel": "modeling_x.XModel"}
    assert json.loads((model / "config.json").read_text())["auto_map"] == auto
    assert own_code.with_code(model, {"org/code": "abc"}) == copy and asked == [("org/code", "abc")]
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "modeling_y.Y"}}))
    assert own_code.with_code(tmp_path / "plain", {}) == tmp_path / "plain"


def test_a_pin_records_the_head_of_each_repository_its_code_comes_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"auto_map": {"AutoModel": "org/code--m.M", "AutoTokenizer": ["org/tok--t.T", None]}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(hunt_models, "hf_hub_download", lambda name, file, revision: str(tmp_path / file))

    class Api:
        def model_info(self, repo: str) -> SimpleNamespace:
            return SimpleNamespace(sha=f"{repo}@head")

    monkeypatch.setattr(hunt_models, "HfApi", Api)
    assert hunt_models.code_pins("org/m", "1") == {"org/code": "org/code@head", "org/tok": "org/tok@head"}
    (tmp_path / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "m.M"}}))
    assert hunt_models.code_pins("org/m", "1") == {}


def test_models_are_read_from_the_files_about_embeddings(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "embedding_models.mdx").write_text("Use `Alibaba-NLP/gte-Qwen2-7B-instruct` or docs/x/y.")
    (tmp_path / "docs" / "chat.mdx").write_text("Use `org/chat-model`.")
    assert list(mentioned(tmp_path)) == ["Alibaba-NLP/gte-Qwen2-7B-instruct"]


def test_the_values_a_field_takes_are_counted_from_real_configs_and_read_newest_first(tmp_path: Path) -> None:
    listed = [
        {"name": "a/x", "revision": "1", "gated": False, "files": ["config.json"]},
        {"name": "a/y", "revision": "2", "gated": False, "files": ["config.json"]},
        {"name": "a/z", "revision": "3", "gated": True, "files": ["config.json"]},
        {"name": "a/w", "revision": "4", "gated": False, "files": ["modules.json"]},
    ]
    configs = {
        "a/x": {"hidden_act": "gelu", "is_decoder": True, "layer_norm_eps": 1e-12, "architectures": ["B"]},
        "a/y": {"hidden_act": "gelu_new", "is_decoder": 1, "layer_norm_eps": 1e-12},
    }
    fields, skipped = count_values(listed, lambda name, revision: configs[name])
    assert fields["hidden_act"] == [["gelu", 1], ["gelu_new", 1]]
    assert fields["is_decoder"] == [[1, 1], [True, 1]] and fields["layer_norm_eps"] == [[1e-12, 2]]
    assert "architectures" not in fields and skipped == {"a/z": "gated", "a/w": "no config.json"}
    assert field_values(tmp_path) == {}
    for stamp, act in (("2026-01-01", "old"), ("2026-12-18", "gelu")):
        payload = {"fields": {"hidden_act": [[act, 3]]}}
        (tmp_path / f"fields-{stamp}.json").write_text(json.dumps(payload))
    assert field_values(tmp_path) == {"hidden_act": ["gelu"]}


def test_coverage_takes_one_model_per_architecture_in_order_of_use_until_it_holds_95_percent() -> None:
    def entry(name: str, arch: str, downloads: int, **more) -> dict:
        base = {"name": name, "revision": "r", "downloads": downloads, "architectures": [arch], "gated": False}
        return {**base, "parameters": 1000, "files": ["modules.json"], **more}

    listed = [
        entry("a/big", "Bert", 900, parameters=10**12),
        entry("a/small", "Bert", 500),
        entry("a/locked", "Xlm", 300, gated=True),
        entry("a/open", "Xlm", 100),
        entry("a/sparse", "Splade", 5000),
        entry("a/unsized", "Rare", 60, parameters=None),
        entry("a/tail", "Tail", 40),
    ]
    pooled = [{"type": "sentence_transformers.models.Pooling"}]
    modules = {e["name"]: pooled for e in listed} | {"a/sparse": [{"type": "x.SpladePooling"}]}
    result = cover(
        listed, 1e9, lambda name, rev: modules[name], lambda name, rev: 800 if name == "a/unsized" else None
    )
    assert [g["architectures"] for g in result["groups"]] == ["Bert", "Xlm", "Rare"]
    bert, xlm, rare = result["groups"]
    assert bert["pick"]["name"] == "a/small" and "do not fit" in bert["dropped"]["a/big"]
    assert xlm["pick"]["name"] == "a/open" and xlm["dropped"] == {"a/locked": "gated, and a box holds no login"}
    assert rare["pick"]["parameters"] == 400 and rare["cumulative"] == pytest.approx(1860 / 1900)
    assert result["covered"] >= 0.95 and "Tail" not in [g["architectures"] for g in result["groups"]]
    assert cover(listed, 1e9, lambda n, r: modules[n], lambda n, r: 800 if n == "a/unsized" else None) == result
    assert pin_key("Org/Multi_Lingual.E5", {"multi-lingual-e5"}) == "multi-lingual-e5-2"


def test_a_box_hunts_its_share_of_the_models_and_its_cpu_engines_take_half_its_processors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = []
    pins = {"models": [{"key": k} for k in "abcde"], "where": {"box": {"vllm": {}}}}
    monkeypatch.setattr(hunt_main, "hunt_pins", lambda: pins)
    monkeypatch.setattr(hunt_main, "show", lambda *args: None)
    monkeypatch.setattr(
        hunt_main.subprocess, "run", lambda command: ran.append(command[4]) or SimpleNamespace(returncode=0)
    )
    hunt_main.run_campaign("box", "cuda", [], [], "1/2")
    assert ran == ["b", "d"]
    monkeypatch.setattr(hunt_base.os, "cpu_count", lambda: 32)
    assert hunt_base.run_limits(False, "box-cpu") == ("--cpuset-cpus", "0-15")
    assert hunt_base.run_limits(False) == hunt_base.LAPTOP_LIMITS
    assert hunt_base.run_limits(True) == ("--gpus", "all", "-e", "NVIDIA_DISABLE_REQUIRE=1")
    stored = {"where": {"laptop": {"tei": {"images": {"serve": "x@sha256:1"}}}}, "models": []}
    monkeypatch.setattr(hunt_base, "PINS", tmp_path / "hunt.json")
    (tmp_path / "hunt.json").write_text(json.dumps(stored))
    assert hunt_base.hunt_pins()["where"]["box-cpu"] == stored["where"]["laptop"]


@pytest.mark.parametrize(("device", "freed"), [("cuda", 1), ("cpu", 0)])
def test_session_open_frees_cached_gpu_memory_before_an_engine_starts(monkeypatch, tmp_path, device, freed):
    from embedparity.hunt.prove import session as session_module

    calls = []
    monkeypatch.setattr(session_module.torch.cuda, "empty_cache", lambda: calls.append("freed"))

    @contextmanager
    def fake_engine(*args, **kwargs):
        calls.append("started")
        yield SimpleNamespace(port=1)

    monkeypatch.setattr(session_module, "served_engine", fake_engine)
    session = object.__new__(session_module.Session)
    session.key, session.device, session.out, session.started = "m", device, tmp_path, {}
    session.pins, session.entry, session.where, session.snapshot = {}, {}, "box", tmp_path
    with session.open("tei", Config("tei"), "hub"):
        pass
    assert calls == ["freed"] * freed + ["started"]
