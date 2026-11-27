"""Load Stage-1 SkillAgent adapters into inference-time Qwen runtimes."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def language_generation(model):
    """Keep latent-only SkillAgent LoRA out of pretrained language decoding.

    Stage1 never supervises the LM head. Its adapters remain active for risk
    representations, but can destroy instruction following when used to decode.
    Sharing the base weights saves VRAM without conflating these objectives.
    """
    text = model.model.language_model
    if hasattr(text, "disable_adapter"):
        with text.disable_adapter():
            yield
    else:
        yield


def attach_stage1_skill_lora(model, stage1_state: dict | None,
                             target_modules=None, lora_alpha: float | None = None):
    """Attach the same PEFT adapter layout used by ``models.SkillAgent``.

    ``model`` is the full Qwen conditional-generation model. Its text module is
    ``model.model.language_model``. Stage-1 stores keys below
    ``skill_agent.llm.``; only adapter tensors are copied because the base Qwen
    weights already come from the same pretrained directory.
    """
    if not stage1_state:
        return False
    adapter = {}
    prefix = "skill_agent.llm."
    for key, value in stage1_state.items():
        if not key.startswith(prefix):
            continue
        local = key[len(prefix):]
        if ".lora_A." in local or ".lora_B." in local:
            adapter[local] = value
    if not adapter:
        return False

    from peft import LoraConfig, get_peft_model

    first_a = next(value for key, value in adapter.items() if ".lora_A." in key)
    rank = int(first_a.shape[0])
    alpha = float(lora_alpha if lora_alpha is not None else 2 * rank)

    text_model = model.model.language_model
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=list(target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]),
        bias="none",
    )
    text_model = get_peft_model(text_model, cfg)
    missing, unexpected = text_model.load_state_dict(adapter, strict=False)
    bad_missing = [k for k in missing if ".lora_" in k]
    bad_unexpected = [k for k in unexpected if ".lora_" in k]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Stage-1 Qwen LoRA load mismatch: missing={bad_missing[:4]} "
            f"unexpected={bad_unexpected[:4]}"
        )
    model.model.language_model = text_model
    return True


def load_stage1_vis_proj(module, stage1_state: dict | None) -> bool:
    """Copy the Stage-1 visual projection into a runtime module."""
    if not stage1_state:
        return False
    prefix = "skill_agent.vis_proj."
    state = {
        key[len(prefix):]: value
        for key, value in stage1_state.items()
        if key.startswith(prefix)
    }
    if not state:
        return False
    module.load_state_dict(state)
    return True
