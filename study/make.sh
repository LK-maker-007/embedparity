#!/usr/bin/env bash
# Regenerates every number of the paper from the committed inputs, each results file with its provenance
set -euo pipefail
cd "$(dirname "$0")/.."
osaudit="${OSAUDIT:-osaudit}"
py="${PYTHON:-.venv/bin/python}"
mkdir -p study/results

hunt=(results/box-2026-12-17-embedparity-hunt-2026-12-17/results results/box-2026-12-20-embedparity-final-2026-12-20-*/results)
inputs=(--input results/phase3-report-2026-12-16/report.json --input results/pins/hunt.json)
scores=()
for root in "${hunt[@]}"; do
    for run in "$root"/hunt/runs/box/*/*/default/run.json; do
        inputs+=(--input "$run")
        cell="${run#"$root"/hunt/runs/box/}"
        score="$root/hunt/default/box/${cell%/default/run.json}/score.json"
        if [ -f "$score" ]; then
            inputs+=(--input "$score")
            scores+=("$score")
        fi
    done
done
"$osaudit" run "${inputs[@]}" -o study/results/stage1.json -- "$py" study/stage1.py \
    --phase3 results/phase3-report-2026-12-16/report.json --hunt "${hunt[@]}" --pins results/pins/hunt.json \
    --tex paper/tables/stage1.tex --macros paper/tables/stage1-numbers.tex

"$osaudit" run --input findings -o study/results/stage2.json -- "$py" study/stage2.py findings \
    --tex paper/tables/stage2.tex --macros paper/tables/stage2-numbers.tex

"$osaudit" run --no-input "the settings are constants in the code the instrument imports" \
    -o study/results/method.json -- "$py" study/method.py

harm=results/hunt/harm/laptop/minilm-l6/tei/pooling=cls-hub/harm.json
words=(results/hunt/paths/laptop/minilm-l6/llamacpp/run.json results/hunt/paths/laptop/minilm-l6/ollama/run.json)
# A finding moves between verdict folders, so each is found by its folder name
finding() { local found=(findings/*/"$1"/finding.json); [ -f "${found[0]}" ] && echo "${found[0]}"; }
cache=$(finding sglang-qwen3-06b-P-alone-9f478e87056d)
limit=$(finding llamacpp-minilm-l6-R-1214f180f8c3)
special=$(finding tei-mpnet-R-00a9d1c911c6)
bfloat16=$(finding sglang-qwen3-06b-N-2ae4841bb501)
# Each box of the earlier run checked its references against the published scores; the TEI box's records hold all ten
earlier=(results/box-2026-12-16-embedparity-phase3-2026-12-16-tei/results/phase3/*/tei/run.json)
facts=(--input results/pins/cover.json --input "$harm" --input "${words[0]}" --input "${words[1]}" --input "$cache")
facts+=(--input "$limit" --input "$special" --input "$bfloat16")
for file in "${earlier[@]}" "${scores[@]}"; do facts+=(--input "$file"); done
"$osaudit" run "${facts[@]}" -o study/results/facts.json -- \
    "$py" study/facts.py --cover results/pins/cover.json --pooling-harm "$harm" --long-word "${words[@]}" \
    --cache-finding "$cache" --limit-finding "$limit" --special-finding "$special" --bfloat16-finding "$bfloat16" \
    --reproduction "${earlier[@]}" --hunt-scores "${scores[@]}"
