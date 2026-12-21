# results

The run records the paper reads. The rest of each run, about 17 GB of raw passes, stays out of git; `study/make.sh` names every file used here.

| path | what is in it |
|---|---|
| `pins/hunt.json` | the hunter's models at fixed revisions, and the engine images for each place it runs (`laptop`, `box`, `box-cpu`) |
| `pins/cover.json` | the coverage rule's architectures and their picks from the Hub's 1,000 most-downloaded embedding models |
| `pins/phase3.json`, `pins/images.json` | the first study's models, engines and cells, and the TEI image digest of each release it measured |
| `phase3-report-2026-12-16/report.json` | the first study's default cells, the ones Table 1 marks with a dagger |
| `box-2026-12-16-embedparity-phase3-2026-12-16-tei/` | that study's record for each model on its TEI machine, with the reference's check against the published score |
| `box-2026-12-17-embedparity-hunt-2026-12-17/` | the hunter's first GPU session |
| `box-2026-12-20-embedparity-final-2026-12-20-N/` | the final session, one folder per machine N; machine 5 was never rented, as no GPU was free |
| `hunt/` | records made in the laptop place: the TEI pooling harm and the long-word paths |

A `box-<pull date>-<machine name>/` folder keeps the layout the machine wrote, `results/hunt/runs/...` and `results/hunt/default/...`, so the paths in each results file's provenance and in each finding resolve as recorded.
