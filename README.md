# embedparity

embedparity looks for silent bugs in embedding servers (TEI, vLLM, SGLang, Ollama and llama.cpp) and measures what each one costs retrieval. The yardstick is the sentence-transformers float32 reference, the one behind published MTEB scores.

A silent bug returns HTTP 200 with a wrong vector. Nothing in a log shows it; search just gets worse.

## What it does

`python -m embedparity.hunt auto MODEL ENGINE WHERE` runs the whole chain for one model on one engine, and `campaign` runs it over many:

1. **Attack.** It generates about 1,000 inputs per model (natural sentences, lengths around the model's limit, scripts, special tokens, shared prefixes). It sends them alone, in batches, reordered, repeated, duplicated and under concurrent load, then mutates the inputs that came closest to failing. It also tries every route, caching switch, chunking switch and precision the engine's own help lists, and replays traces of overlapping and cancelled requests.
2. **Judge.** Oracles compare each vector with the reference, with the engine's own other answers for the same text, and with what the engine reports about its settings. A 16-bit path is judged against what the reference itself loses at that type, so rounding is not reported as a bug.
3. **Prove.** Each failure is replayed on three fresh servers, or as the whole sequence when the fault needs earlier requests. It is then shrunk to the smallest input or sequence that still fails, located among the engine's paths, explained by changing the reference one setting at a time, and turned into a script that starts the server and shows the fault.
4. **Measure harm.** nDCG@10 on SciFact against the reference, with a paired sign-flip test and a bootstrap interval, by cosine and, where vector lengths are off, by dot product.
5. **Triage.** It searches the engine's issues, pull requests and review comments, and ranks the reports by their best passage. A person reads them and signs a verdict: known, by design, false alarm, or no report found.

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
| `session/` | building, launching, pulling and watching a rented GPU machine |
| `tests/` | the same split as the code; every oracle fires on a planted fault before it meets a real engine |
| `findings/` | every finding the hunter has made, one folder each, sorted by verdict |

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
