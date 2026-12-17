# Findings

Built from the hunter's ledgers by `python -m embedparity.hunt catalog`.

## no-report-found (0)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|

## known (6)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|
| [sglang-qwen3-06b-P-alone-1ab2043d2dc6](known/sglang-qwen3-06b-P-alone-1ab2043d2dc6/) | sglang qwen3-06b box | P/alone on switch:--enable-hierarchical-cache=on, prefix | 3 | sequence | - | - | - | https://github.com/sgl-project/sglang/pull/52221#discussion_r4960772852 |
| [sglang-qwen3-06b-P-alone-35c1b6751ae9](known/sglang-qwen3-06b-P-alone-35c1b6751ae9/) | sglang qwen3-06b box | P/alone on switch:--enable-hierarchical-cache=on, length | 23 | sequence | - | - | - | https://github.com/sgl-project/sglang/pull/52221#discussion_r4960772852 |
| [llamacpp-minilm-l6-D-8e234cc70895](known/llamacpp-minilm-l6-D-8e234cc70895/) | llamacpp minilm-l6 laptop | D on default:default, natural | 500 | 1 characters | engine=llamacpp | yes | SciFact +0.0091 (p 0.907) | https://github.com/ggml-org/llama.cpp/issues/25210 |
| [sglang-qwen3-06b-P-alone-9f478e87056d](known/sglang-qwen3-06b-P-alone-9f478e87056d/) | sglang qwen3-06b box | P/alone on switch:--enable-hierarchical-cache=on, unicode | 4 | sequence | - | - | - | https://github.com/sgl-project/sglang/pull/52221#discussion_r4960772852 |
| [llamacpp-minilm-l6-S7-dimensions-df61d3697b70](known/llamacpp-minilm-l6-S7-dimensions-df61d3697b70/) | llamacpp minilm-l6 laptop | S7/dimensions on default:default, natural | 500 | - | - | - | SciFact +0.0091 (p 0.907) | https://github.com/ggml-org/llama.cpp/issues/25210 |
| [sglang-qwen3-06b-P-alone-e6cf4435fe93](known/sglang-qwen3-06b-P-alone-e6cf4435fe93/) | sglang qwen3-06b box | P/alone on switch:--enable-hierarchical-cache=on, natural | 20 | sequence | - | - | - | https://github.com/sgl-project/sglang/pull/52221#discussion_r4960772852 |

## by-design (1)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|
| [ollama-minilm-l6-S7-alone-325fffc4d1cb](by-design/ollama-minilm-l6-S7-alone-325fffc4d1cb/) | ollama minilm-l6 laptop | S7/alone on route:/api/embeddings, edge | 1 | 0 characters | route=/api/embeddings | yes | - | https://github.com/ollama/ollama/pull/2326 |

## false-alarm (1)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|
| [llamacpp-minilm-l6-A-effect-b12a0d698cab](false-alarm/llamacpp-minilm-l6-A-effect-b12a0d698cab/) | llamacpp minilm-l6 laptop | A-effect on setting:--ctx-size=64 | 1 | - | - | yes | - | llama.cpp pads the context to 256, so --ctx-size 64 is the same server (FINDINGS N5) |

## not-read (22)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|
| [tei-mpnet-R-00a9d1c911c6](not-read/tei-mpnet-R-00a9d1c911c6/) | tei mpnet laptop | R on files:without onnx openvino, special | 3 | 4 characters | - | - | - | - |
| [sglang-qwen3-06b-A-reported-0802c0a8b409](not-read/sglang-qwen3-06b-A-reported-0802c0a8b409/) | sglang qwen3-06b box | A-reported on switch:--disable-radix-cache=on | 1 | - | - | - | - | - |
| [llamacpp-minilm-l6-R-1214f180f8c3](not-read/llamacpp-minilm-l6-R-1214f180f8c3/) | llamacpp minilm-l6 laptop | R on default:default, length | 18 | 1018 characters | {"limit": [256, 512]} | yes | SciFact +0.0091 (p 0.907) | - |
| [ollama-minilm-l6-U-18653bc4482d](not-read/ollama-minilm-l6-U-18653bc4482d/) | ollama minilm-l6 laptop | U on default:default, edge | 2 | - | - | - | - | - |
| [tei-pmpnet-R-2766287adda3](not-read/tei-pmpnet-R-2766287adda3/) | tei pmpnet laptop | R on default:default, special | 2 | 5 characters | - | yes | SciFact -0.0016 (p 0.250) | - |
| [sglang-qwen3-06b-N-2ae4841bb501](not-read/sglang-qwen3-06b-N-2ae4841bb501/) | sglang qwen3-06b box | N on precision:--dtype=bfloat16 | 1002 | 1 characters | {"normalised in": ["float32", "bfloat16"]} | - | - | - |
| [ollama-minilm-l6-R-2bf8350712a1](not-read/ollama-minilm-l6-R-2bf8350712a1/) | ollama minilm-l6 laptop | R on default:default, edge | 2 | 102 characters | - | yes | - | - |
| [tei-minilm-l6-A-effect-3a6ba6bbe892](not-read/tei-minilm-l6-A-effect-3a6ba6bbe892/) | tei minilm-l6 laptop | A-effect on setting:--pooling=cls | 1 | - | files=hub | yes | - | - |
| [llamacpp-minilm-l6-R-55d41b02e9ce](not-read/llamacpp-minilm-l6-R-55d41b02e9ce/) | llamacpp minilm-l6 laptop | R on default:default, edge | 1 | 102 characters | - | yes | SciFact +0.0091 (p 0.907) | - |
| [sglang-qwen3-06b-N-808aa537f125](not-read/sglang-qwen3-06b-N-808aa537f125/) | sglang qwen3-06b box | N on default:default | 890 | 1 characters | {"normalised in": ["float32", "float16"]} | - | - | - |
| [tei-mpnet-P-served-856cb8c6a2c2](not-read/tei-mpnet-P-served-856cb8c6a2c2/) | tei mpnet laptop | P/served on files:without onnx openvino, special | 3 | 4 characters | - | - | - | - |
| [tei-mpnet-P-alone-87e8c0770648](not-read/tei-mpnet-P-alone-87e8c0770648/) | tei mpnet laptop | P/alone on files:without onnx openvino, special | 3 | 4 characters | - | - | - | - |
| [llamacpp-minilm-l6-T-8e3a0390da81](not-read/llamacpp-minilm-l6-T-8e3a0390da81/) | llamacpp minilm-l6 laptop | T on default:default, edge | 2 | 102 characters | - | - | SciFact +0.0091 (p 0.907) | - |
| [tei-minilm-l6-A-effect-aa29e4ba526c](not-read/tei-minilm-l6-A-effect-aa29e4ba526c/) | tei minilm-l6 laptop | A-effect on setting:normalize=off | 1 | - | files=hub | yes | - | - |
| [tei-ko-sroberta-R-b682b46be5b6](not-read/tei-ko-sroberta-R-b682b46be5b6/) | tei ko-sroberta laptop | R on precision:--dtype=float16, special | 2 | 5 characters | - | yes | SciFact -0.0002 (p 0.125) | - |
| [tei-ko-sroberta-R-ba5309244ec8](not-read/tei-ko-sroberta-R-ba5309244ec8/) | tei ko-sroberta laptop | R on files:without onnx openvino, special | 2 | 5 characters | - | yes | SciFact +0.0000 (p 1.000) | - |
| [llamacpp-minilm-l6-U-c5cac5bf1688](not-read/llamacpp-minilm-l6-U-c5cac5bf1688/) | llamacpp minilm-l6 laptop | U on default:default, length | 20 | - | - | - | SciFact +0.0091 (p 0.907) | - |
| [tei-mpnet-R-c858fda8bcc4](not-read/tei-mpnet-R-c858fda8bcc4/) | tei mpnet laptop | R on precision:--dtype=float16, special | 4 | 4 characters | - | - | - | - |
| [tei-mpnet-R-d1b762f801f3](not-read/tei-mpnet-R-d1b762f801f3/) | tei mpnet laptop | R on precision:--dtype=float16, length | 12 | 164 characters | - | - | - | - |
| [tei-ko-sroberta-P-served-e43aecc32231](not-read/tei-ko-sroberta-P-served-e43aecc32231/) | tei ko-sroberta laptop | P/served on files:without onnx openvino, special | 2 | 5 characters | - | yes | SciFact +0.0000 (p 1.000) | - |
| [llamacpp-minilm-l6-U-e638f4e2262c](not-read/llamacpp-minilm-l6-U-e638f4e2262c/) | llamacpp minilm-l6 laptop | U on default:default, edge | 1 | - | - | - | SciFact +0.0091 (p 0.907) | - |
| [tei-ko-sroberta-P-alone-fa2e6fe83ddd](not-read/tei-ko-sroberta-P-alone-fa2e6fe83ddd/) | tei ko-sroberta laptop | P/alone on files:without onnx openvino, special | 2 | 5 characters | - | yes | SciFact +0.0000 (p 1.000) | - |

## not-confirmed (0)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|

## dismissed (6)

| finding | where | what failed | inputs | smallest | cause or separating path | script | harm | verdict |
|---|---|---|---|---|---|---|---|---|
| [tei-minilm-l6-E-2f76f8d03a10](dismissed/tei-minilm-l6-E-2f76f8d03a10/) | tei minilm-l6 laptop | E on setting:--tokenization-workers=8, natural | 4 | - | - | - | - | noise, not a fault: two float replies of the same texts differ as often as a float and a base64 reply (for example 24 and 22 of 500 rows), by at most 4.5e-8 in float32 and 4.1e-4 in float16; the check now measures the engine's own noise first |
| [tei-minilm-l6-E-3d2a254534b3](dismissed/tei-minilm-l6-E-3d2a254534b3/) | tei minilm-l6 laptop | E on setting:--dtype=float16, natural | 85 | - | - | - | - | noise, not a fault: two float replies of the same texts differ as often as a float and a base64 reply (for example 24 and 22 of 500 rows), by at most 4.5e-8 in float32 and 4.1e-4 in float16; the check now measures the engine's own noise first |
| [tei-minilm-l6-E-830643918db8](dismissed/tei-minilm-l6-E-830643918db8/) | tei minilm-l6 laptop | E on default:default, natural | 16 | - | - | - | - | noise, not a fault: two float replies of the same texts differ as often as a float and a base64 reply (for example 24 and 22 of 500 rows), by at most 4.5e-8 in float32 and 4.1e-4 in float16; the check now measures the engine's own noise first |
| [tei-minilm-l6-E-86d2eb203d1c](dismissed/tei-minilm-l6-E-86d2eb203d1c/) | tei minilm-l6 laptop | E on setting:--dtype=float32, natural | 13 | - | - | - | - | noise, not a fault: two float replies of the same texts differ as often as a float and a base64 reply (for example 24 and 22 of 500 rows), by at most 4.5e-8 in float32 and 4.1e-4 in float16; the check now measures the engine's own noise first |
| [tei-minilm-l6-E-b93440d806a5](dismissed/tei-minilm-l6-E-b93440d806a5/) | tei minilm-l6 laptop | E on setting:--max-concurrent-requests=128, natural | 8 | - | - | - | - | noise, not a fault: two float replies of the same texts differ as often as a float and a base64 reply (for example 24 and 22 of 500 rows), by at most 4.5e-8 in float32 and 4.1e-4 in float16; the check now measures the engine's own noise first |
| [tei-minilm-l6-E-c659e4068e24](dismissed/tei-minilm-l6-E-c659e4068e24/) | tei minilm-l6 laptop | E on setting:--tokenization-workers=1, natural | 9 | - | - | - | - | noise, not a fault: two float replies of the same texts differ as often as a float and a base64 reply (for example 24 and 22 of 500 rows), by at most 4.5e-8 in float32 and 4.1e-4 in float16; the check now measures the engine's own noise first |
