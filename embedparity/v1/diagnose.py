from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mteb
import torch
from mteb.models import EncoderProtocol

from embedparity.core.encoders import record_encode

PromptOverride = Callable[[str | None, str | None], str | None]
VARIANTS = ("fp16", "bf16", "no-prompt", "model-prompts", "padding-flipped", "eager-attention", "max-512")


@dataclass(frozen=True)
class ManualHypothesis:
    task: str
    find: str
    replace: str
    source: str


def verdict(closing: Sequence[str]) -> str:
    if not closing:
        return "unexplained"
    return "explained" if len(closing) == 1 else "several"


def variant_model_kwargs(variant: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"dtype": {"fp16": torch.float16, "bf16": torch.bfloat16}.get(variant, torch.float32)}
    if variant == "eager-attention":
        kwargs["attn_implementation"] = "eager"
    return kwargs


def no_prompt(prompt_type: str | None, prompt: str | None) -> str:
    return ""


def model_prompts(prompts: dict[str, str]) -> PromptOverride:
    def override(prompt_type: str | None, prompt: str | None) -> str:
        return prompts.get(prompt_type, "") if prompt_type else ""

    return override


def prepare_variant(wrapper: EncoderProtocol, variant: str) -> PromptOverride | None:
    model = wrapper.model
    if variant == "no-prompt":
        return no_prompt
    if variant == "model-prompts":
        return model_prompts(dict(model.prompts))
    if variant == "padding-flipped":
        tokenizer = model[0].tokenizer
        tokenizer.padding_side = "left" if tokenizer.padding_side == "right" else "right"
    if variant == "max-512":
        model.max_seq_length = 512
    return None


def run_variant(
    model_name: str,
    revision: str,
    task: str,
    published: float,
    out_dir: Path,
    device: str,
    model_kwargs: dict[str, Any],
    setup: Callable[[EncoderProtocol], PromptOverride | None],
) -> dict[str, Any]:
    wrapper = None
    # A variant that cannot run on this model or machine (out of memory, an unsupported dtype or attention) is a
    # result to report, not a reason to lose the stage
    try:
        wrapper = mteb.get_model(model_name, revision=revision, device=device, model_kwargs=model_kwargs)
        override = setup(wrapper)
        with record_encode(wrapper, prompt_override=override) as calls:
            result = mteb.evaluate(
                wrapper,
                mteb.get_task(task),
                cache=None,
                prediction_folder=out_dir / "predictions",
                encode_kwargs={"batch_size": 32},
                co2_tracker=False,
            )
        score = float(result.task_results[0].scores["test"][0]["main_score"])
        return {"score": score, "gap": abs(score - published), "prompts": sorted({c.prompt or "" for c in calls})}
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    finally:
        del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def diagnose(
    model_name: str,
    revision: str,
    task: str,
    published: float,
    out_dir: Path,
    device: str,
    tolerance: float,
    manual: Sequence[ManualHypothesis] = (),
) -> dict[str, Any]:
    variants = {
        variant: run_variant(
            model_name,
            revision,
            task,
            published,
            out_dir / variant,
            device,
            variant_model_kwargs(variant),
            lambda wrapper, variant=variant: prepare_variant(wrapper, variant),
        )
        for variant in VARIANTS
    }
    closing = sorted(name for name, result in variants.items() if result.get("gap", float("inf")) <= tolerance)
    record: dict[str, Any] = {
        "published": published,
        "variants": variants,
        "closing": closing,
        "verdict": verdict(closing),
    }

    for index, hypothesis in enumerate(h for h in manual if h.task == task):
        applied = []

        def replacing(
            prompt_type: str | None, prompt: str | None, h: ManualHypothesis = hypothesis, seen: list = applied
        ) -> str | None:
            if prompt and h.find in prompt:
                seen.append(prompt_type)
                return prompt.replace(h.find, h.replace)
            return prompt

        result = run_variant(
            model_name,
            revision,
            task,
            published,
            out_dir / f"manual-{index}",
            device,
            variant_model_kwargs("reference"),
            lambda wrapper, override=replacing: override,
        )
        if not applied:
            result["error"] = f"{hypothesis.find!r} never occurred in a prompt"
        record.setdefault("manual", []).append(
            {"find": hypothesis.find, "replace": hypothesis.replace, "source": hypothesis.source, **result}
        )
    return record
