from __future__ import annotations

from embedparity.hunt.attack.flags import Config, config_for, configs, control, parse_help, select, values

CLAP = """Usage: text-embeddings-router [OPTIONS] --model-id <MODEL_ID>

Options:
      --dtype <DTYPE>
          The dtype to be forced upon the model

          [possible values: float16, float32]

      --pooling <POOLING>
          Optionally control the pooling method for embedding models.

          Possible values:
          - cls:        Select the CLS token as embedding
          - mean:       Apply Mean pooling to the model embeddings

      --max-batch-tokens <MAX_BATCH_TOKENS>
          **IMPORTANT** This is one critical control to allow maximum usage of the available hardware.
          For `max_batch_tokens=1000`, you could fit `10` queries of `total_tokens=100`.

          [default: 16384]

      --max-batch-requests <MAX_BATCH_REQUESTS>
          Optionally control the maximum number of individual requests in a batch

  -p, --port <PORT>
          The port to listen on

          [default: 3000]
"""

LLAMA = """----- common params -----

-c,    --ctx-size N                     size of the prompt context (default: 0, 0 = loaded from model)
-ub,   --ubatch-size N                  physical maximum batch size (default: 512)
-fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')
--rope-freq-scale N                     RoPE frequency scaling factor, expands context by a factor of 1/N
-cb,   --cont-batching, -nocb, --no-cont-batching
                                        whether to enable continuous batching (a.k.a dynamic batching)
                                        (default: enabled)
--cache-prompt, --no-cache-prompt       whether to enable prompt caching (default: enabled)
--swa-full                              use full-size SWA cache (default: false)
--pooling {none,mean,cls,last,rank}     pooling type for embeddings, use model default if unspecified
--prio N                                set process/thread priority : low(-1), normal(0) (default: 0)
--kv-unified-per-slot N                 context limit per parallel slot (default: unset, behavior unchanged).
                                        when set without -c/--ctx-size, the shared KV pool is sized to
                                        n_parallel*N
"""

OLLAMA = """Environment Variables:
      OLLAMA_NUM_PARALLEL           Maximum number of parallel requests (0 selects the backend default)
      OLLAMA_FLASH_ATTENTION        Enabled flash attention
      OLLAMA_MAX_TRANSFER_STREAMS   Maximum parallel transfer streams for safetensors model pulls/pushes (default 4)
"""

ARGPARSE = """options:
  --quantization, -q QUANTIZATION
                        Method used to quantize the weights. (default: None)
  --tensor-parallel-size, -tp TENSOR_PARALLEL_SIZE
                        Number of tensor parallel groups. (default: 1)
  --max-num-batched-tokens MAX_NUM_BATCHED_TOKENS
                        Maximum number of tokens to be processed in a single iteration. (default: None)
  --enable-prefix-caching, --no-enable-prefix-caching
                        Whether to enable prefix caching. (default: None)
  --dtype {auto,bfloat16,float,float16,float32,half}
                        Data type for model weights and activations. (default: auto)
"""


def by_name(flags):
    return {f.name: f for f in flags}


def test_clap_flags_and_word_boundaries():
    flags, unparsed = parse_help("tei", CLAP)
    found = by_name(flags)
    assert found["--dtype"].choices == ("float16", "float32")
    assert found["--pooling"].choices == ("cls", "mean")
    assert found["--max-batch-tokens"].kind == "int"
    assert found["--max-batch-tokens"].default == "16384"
    assert found["--max-batch-requests"].kind == "int"
    assert "Options:" in unparsed
    preserving, changing = select(flags)
    # "IMPORTANT" contains "port" and "you could fit" contains "fit"; neither may drop the flag
    assert [f.name for f in preserving] == ["--dtype", "--max-batch-tokens", "--max-batch-requests"]
    assert [f.name for f in changing] == ["--pooling"]


def test_llama_table_negative_forms_and_changing_flags():
    flags, unparsed = parse_help("llamacpp", LLAMA)
    found = by_name(flags)
    assert unparsed == ["----- common params -----"]
    assert found["--flash-attn"].choices == ("on", "off", "auto")
    assert found["--cont-batching"].kind == "bool"
    assert found["--cont-batching"].negative == "--no-cont-batching"
    assert found["--cache-prompt"].default == "enabled"
    preserving, changing = select(flags)
    names = [f.name for f in preserving]
    assert "--cache-prompt" in names and "--cont-batching" in names and "--swa-full" in names
    assert "--prio" not in names
    # "the shared KV pool" sizes memory; only "pooling" or "pooler" names a change to the computation
    assert "--kv-unified-per-slot" in names
    assert sorted(f.name for f in changing) == ["--pooling", "--rope-freq-scale"]


def test_values_follow_the_rules():
    flags = by_name(parse_help("llamacpp", LLAMA)[0])
    assert values(flags["--ubatch-size"]) == ["128", "256", "1024"]
    assert values(flags["--ctx-size"]) == ["1", "8"]
    assert values(flags["--flash-attn"]) == ["on", "off"]
    assert config_for(flags["--cache-prompt"], "on").args == ("--no-cache-prompt",)
    assert config_for(flags["--swa-full"], "on").args == ("--swa-full",)


def test_environment_flags():
    flags, _ = parse_help("ollama", OLLAMA)
    found = by_name(flags)
    assert found["OLLAMA_NUM_PARALLEL"].kind == "int"
    assert found["OLLAMA_FLASH_ATTENTION"].kind == "bool"
    preserving, _ = select(flags)
    assert [f.name for f in preserving] == ["OLLAMA_NUM_PARALLEL", "OLLAMA_FLASH_ATTENTION"]
    built = configs("ollama", preserving)
    assert built[0].args == () and built[0].env == {}
    assert [c.env for c in built[1:]] == [
        {"OLLAMA_NUM_PARALLEL": "1"},
        {"OLLAMA_NUM_PARALLEL": "8"},
        {"OLLAMA_FLASH_ATTENTION": "1"},
    ]


def test_argparse_format():
    flags, _ = parse_help("vllm", ARGPARSE)
    found = by_name(flags)
    assert found["--max-num-batched-tokens"].kind == "int"
    assert values(found["--max-num-batched-tokens"]) == ["1", "8"]
    assert found["--enable-prefix-caching"].negative == "--no-enable-prefix-caching"
    assert found["--dtype"].choices == ("auto", "bfloat16", "float", "float16", "float32", "half")
    preserving, _ = select(flags)
    names = {f.name for f in preserving}
    assert names == {"--max-num-batched-tokens", "--enable-prefix-caching", "--dtype", "--quantization"} | {
        "--tensor-parallel-size"
    }


def test_the_control_sets_pooling_away_from_the_model_own():
    _, changing = select(parse_help("llamacpp", LLAMA)[0])
    assert control("llamacpp", changing, "mean") == Config("llamacpp", ("--pooling", "cls"), {}, "--pooling", "cls")
    assert control("llamacpp", changing, "cls").value == "mean"
    _, none = select(parse_help("ollama", OLLAMA)[0])
    assert control("ollama", none, "mean") is None


def test_a_short_alias_after_a_comma_keeps_the_value_placeholder():
    found = by_name(parse_help("vllm", ARGPARSE)[0])
    assert found["--quantization"].kind == "str"
    assert found["--tensor-parallel-size"].kind == "int"
    assert found["--enable-prefix-caching"].kind == "bool"
