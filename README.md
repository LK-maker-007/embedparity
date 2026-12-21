# embedparity

embedparity looks for silent bugs in embedding servers (TEI, vLLM, SGLang, Ollama and llama.cpp) and measures what each one costs retrieval. The yardstick is the model run by sentence-transformers at float32, which reproduces the published MTEB SciFact score of eight of ten models within 0.002.

A silent bug returns HTTP 200 with a wrong vector. Nothing in a log shows it; search just gets worse.

## What it does

`python -m embedparity.hunt auto MODEL ENGINE WHERE` runs the whole chain for one model on one engine, and `campaign` runs it over many. `python -m embedparity.hunt measure MODEL ENGINE WHERE` scores only the default server on SciFact, for the table of default serving:

1. **Attack.** It generates about 1,000 inputs per model (natural sentences, lengths around the model's limit, scripts, special tokens, shared prefixes). It sends them alone, in batches, reordered, repeated, duplicated and under concurrent load, then mutates the inputs that came closest to failing. It also tries every route, and the caching, chunking and precision switches it picks from the engine's own help text with a fixed word list, and replays traces of overlapping and cancelled requests. Outside the trace search, a server that dies, stops answering or returns a server error is a finding too: its log is kept first, it is started again, and the hunt goes on.
2. **Judge.** Oracles compare each vector with the reference, with the engine's own other answers for the same text, and with what the engine reports about its settings. The engine runs at the number type it picks by itself; how far that type rounds is measured on the default run and sets the pair's tolerance, so rounding is not reported as a bug.
3. **Prove.** Each failure is replayed on three fresh servers, or as the whole sequence when the fault needs earlier requests. It is then shrunk to the smallest input or sequence that still fails, located among the engine's paths, and explained by changing the reference until it returns the engine's vectors: the changes tried come from the model's own files, the options sentence-transformers and transformers offer, and the values a thousand published models give each config field. Last, it is turned into a script that starts the server and shows the fault.
4. **Measure harm.** First nDCG@10 on SciFact against the reference. Then a scan: up to 500 queries and 500 documents from every retrieval task of MTEB(eng, v2) and MTEB(Multilingual, v2) with at most 60,000 documents, in the model's languages (100 and 100 on a CPU engine), give the share of texts each finding touches, with a Wilson interval. The task where it fires most, among those the server can embed whole within 30 minutes, is scored in full: nDCG@10 (or the task's own main score), a paired sign-flip test and a bootstrap interval, by cosine and, where vector lengths are off, by dot product. A setting the engine ignores is scored against the reference that applies it.
5. **Triage.** It searches the engine's issues, pull requests and review comments with words taken from the finding itself (the model, the cause's setting, the error line, the input), and ranks the reports by their best passage. A reader reads them and signs a verdict: known, by design, false alarm, or no report found. Every verdict keeps the search terms and the reports it read. A finding counts as new only when the engine's maintainers confirm it; their answer is recorded with `python -m embedparity.hunt upstream`.

## What is written by hand

The hunter's code holds no check written for a known bug, and no list of models or search words. The models it adds come from a rule over the Hub's 1,000 most-downloaded embedding models (`python -m embedparity.hunt cover`); seven pinned before that rule existed were chosen by hand, each with its reason in `results/pins/hunt.json`. These parts are also set by hand, and each is fixed before any run:

- the input families (natural text, lengths around the limit, scripts, special tokens, shared prefixes) and the seven mutation operators;
- the words that pick which of an engine's flags to try, and the words `cache`, `prefix` and `chunk` that mark a switch;
- the words that mark an error line in a server's log (`Error`, `Exception`, `ERROR`, `panic`, `assert`, `FATAL`, `Aborted`, `Segmentation fault`);
- the kinds of change the cause search tries (positions, token types, special tokens, cut lengths, modules, pooling, number types, attention direction, config fields); the values it tries are read from the model and from published models, the kinds are ours, and two of them (positions, a dropped Dense layer) were added after we had met those faults;
- each engine's adapter: its routes, reply shapes and the request field that turns normalisation off;
- the thresholds: tau = 0.9999, the rounding margin, the request limits;
- the first study's calibration (`embedparity/v1/`), which used TEI's tanh GELU as a known control;
- the verdict on each finding, signed by one reader; whether a finding is new is the maintainers' call.

## Layout

| folder | what is in it |
|---|---|
| `embedparity/core/` | the engines, the reference, the gate (tau = 0.9999), scoring and statistics |
| `embedparity/hunt/attack/` | inputs, mutation, passes, paths, settings, request traces, the HTTP client |
| `embedparity/hunt/judge/` | the oracles, the declared-versus-served check, tokenizer disputes, the model's own code in a sealed container |
| `embedparity/hunt/prove/` | confirmation, shrinking, localisation, cause naming, whole-sequence proofs, scripts, harm |
| `embedparity/hunt/triage/` | tracker search, the known-or-new ranking, the findings catalog |
| `embedparity/hunt/commands/` | one module per stage of the command line |
| `embedparity/v1/` | the first study, kept as the baseline and for its controls |
| `session/` | building, launching, pulling and watching rented GPU machines; `plan.json` and `hunt.py` split one plan over several boxes, two lanes each |
| `study/` | the scripts that build the paper's tables and numbers from the run records |
| `paper/` | the paper's LaTeX source |
| `tests/` | the same split as the code; a fake server walks our own code through every oracle and proof step, and is never evidence that the hunter finds bugs |
| `findings/` | every finding the hunter has made, one folder each, sorted by verdict |
| `results/` | the run records the paper reads, listed in `results/README.md` |

At the top level, `osaudit.toml` traces every number in the paper to those records, `uv.lock` pins the laptop environment, `requirements-gpu.txt` pins a rented machine's with hashes, and `.github/workflows/tests.yml` runs the linter and the tests on every push.

## Findings

`findings/README.md` lists every finding, including the known ones the hunter found by itself, with its smallest case, cause, script, harm and verdict. It is rebuilt from the hunter's ledgers with `python -m embedparity.hunt catalog`. The raw passes are too large for git and stay with the runs.

## Running

Python 3.11, Docker, and `uv sync`. On a laptop every container is limited to 4 CPUs and 8 GB:

```shell
python -m embedparity.hunt campaign laptop --model minilm-l6
python -m embedparity.hunt ledger
python -m embedparity.hunt catalog
```

`session/` holds the scripts for a rented GPU machine. Its runs are pinned to image digests and model revisions in `results/pins/hunt.json`.

## License

Apache-2.0, in `LICENSE`.
