"""Step A — risk-card selection agent (PLAN §3 Step A).

Generative selection with the SAME Qwen3-VL-8B weights as Stage-1's SkillAgent,
kept as the single visual entry point: the model reads the (already-extracted)
V-JEPA context tokens projected through the Stage-1-trained vis_proj — pixels
are never re-encoded. Unlike the Stage-1 SkillAgent (which drops lm_head and
emits a continuous embedding), selection needs free text, so this module keeps
the lm_head and generates JSON:

    {"card_id": "<skill_id>", "reason": "<one sentence>"}

Parse failure or unknown card -> one retry with a format reminder; second
failure -> deterministic trigger-rule fallback (bookkept as such — the rule
path is a safety net, not the main road). Reasons are archived per token for
the Stage-3 evolution agent.
"""

import json
import re

import numpy as np
import torch
import torch.nn as nn

from arbwam.models.skill_agent import QWEN_PATH
from arbwam.skills.skill_cards import CARD_INDEX, SKILL_CARDS
from arbwam.stage2.engine.qwen_runtime import (
    attach_stage1_skill_lora, load_stage1_vis_proj)

N_VISUAL = 64   # visual tokens fed to the LLM (same budget as Stage-1)
N_CHOICES = 8   # cards offered per token (seeded random subset of the 25)

_SYSTEM = (
    "You are a driving-risk analyst. The user message begins with embedded "
    "visual features of the current driving scene, followed by the ego state "
    "and a catalog of risk-skill cards. Imagine ONE plausible hazard another "
    "road user or the environment could introduce into THIS scene (do not "
    "default to ego speed unless the scene truly suggests it), and choose the "
    "card matching that hazard. Reply with a single JSON object having exactly "
    "two keys: card_id (one of the listed ids) and reason (under 15 words, "
    "grounded in the scene, no copying card text). No other text."
)

_RETRY_SUFFIX = (
    "\nYour previous answer could not be parsed. Reply with EXACTLY one JSON "
    "object; card_id must be one of the listed ids, copied verbatim."
)

_VIS_MARKER = "<<VISUAL_SCENE>>"


def _card_catalog(order: "list[int] | None" = None) -> str:
    cards = SKILL_CARDS if order is None else [SKILL_CARDS[i] for i in order]
    lines = []
    for c in cards:
        t = c["trigger"]
        req = ", ".join(t["required_agents"]) if t["required_agents"] else "none"
        lines.append(f"- {c['skill_id']}: scene={t['scene']}; requires={req}; "
                     f"ego={t['ego_state']}")
    return "\n".join(lines)


def rule_fallback(state: dict, token: str) -> str:
    """Deterministic ego-state heuristic used only when generation fails twice."""
    speed = state.get("speed_mps", 0.0)
    cmd = state.get("driving_command", "unknown")
    if cmd in ("left", "right"):
        pool = ["ego_unyielding_turn", "other_unyielding_turn", "crossing_unaware"]
    elif speed > 12.0:
        pool = ["ego_speeding", "other_sudden_stop", "other_speeding"]
    elif speed < 2.0:
        pool = ["ego_rear_ended", "pedestrian_crossing", "other_reversing"]
    else:
        pool = ["other_sudden_stop", "ego_distracted", "other_evasive_swerve",
                "pedestrian_crossing"]
    return pool[int(token, 16) % len(pool)] if all(c in "0123456789abcdef" for c in token) \
        else pool[hash(token) % len(pool)]


class CardSelector(nn.Module):
    """Qwen3-VL generative card selection over projected V-JEPA tokens."""

    def __init__(self, stage1_ckpt: "dict | None" = None, device: str = "cuda"):
        super().__init__()
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        self.tokenizer = AutoTokenizer.from_pretrained(str(QWEN_PATH), trust_remote_code=True)
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            str(QWEN_PATH), dtype=torch.bfloat16, trust_remote_code=True)
        del full.model.visual                      # single visual entry point: V-JEPA only
        self.llm = full                            # keeps lm_head for generation
        self.h = getattr(full.config, "text_config", full.config).hidden_size
        for p in self.llm.parameters():
            p.requires_grad = False
        self.stage1_lora_loaded = attach_stage1_skill_lora(
            self.llm, stage1_ckpt)
        for p in self.llm.parameters():
            p.requires_grad = False
        self.llm.eval()

        # visual projection: reuse the Stage-1-trained vis_proj so the LLM sees
        # the same token distribution it was adapted to; fresh init as fallback
        self.vis_proj = nn.Sequential(
            nn.Linear(1024, self.h), nn.GELU(), nn.Linear(self.h, self.h)).to(torch.bfloat16)
        self.vis_proj_loaded = load_stage1_vis_proj(self.vis_proj, stage1_ckpt)
        self.to(device)
        self.device = device

    # ------------------------------------------------------------------ helpers
    def _prompt_embeds(self, state: dict, retry: bool,
                       seed: int = 0) -> "tuple[torch.Tensor, torch.Tensor, list]":
        """Chat-templated prompt split at the visual marker.

        Presents a seeded random SUBSET of N_CHOICES cards instead of all 25:
        a free choice over the full catalog collapses onto one or two
        "comfortable" cards dataset-wide (observed empirically); a per-token
        subset bounds that collapse — the dataset-level card distribution is
        guaranteed to spread while the model still matches cards to the scene
        within its subset.

        Returns (pre_embeds, post_embeds, offered_card_ids); the visual token
        embeddings go between pre and post, INSIDE the user turn, so the
        instruct model sees a well-formed conversation.
        """
        import numpy as np
        order = np.random.default_rng(seed).permutation(len(SKILL_CARDS))[:N_CHOICES].tolist()
        offered = [SKILL_CARDS[i]["skill_id"] for i in order]
        user = (f"{_VIS_MARKER}\nEgo state: speed={state['speed_mps']} m/s, "
                f"command={state['driving_command']}.\nCards:\n{_card_catalog(order)}"
                f"{_RETRY_SUFFIX if retry else ''}")
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        pre, post = text.split(_VIS_MARKER)
        embed = self.llm.get_input_embeddings()
        ids = lambda s: self.tokenizer(s, return_tensors="pt",
                                       add_special_tokens=False).input_ids.to(self.device)
        return embed(ids(pre)), embed(ids(post)), offered

    def _pool_visual(self, vjepa_tokens: torch.Tensor) -> torch.Tensor:
        """(T, N, 1024) -> (1, N_VISUAL, h) projected."""
        flat = vjepa_tokens.reshape(-1, vjepa_tokens.shape[-1])
        idx = torch.linspace(0, flat.shape[0] - 1, N_VISUAL, device=flat.device).long()
        return self.vis_proj(flat[idx][None].to(torch.bfloat16))

    @staticmethod
    def _parse(text: str) -> "tuple[str, str] | None":
        """Tolerant JSON extraction: generation may truncate before the closing
        brace, so fall back to field-level regex when json.loads fails."""
        m = re.search(r"\{.*?\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                cid = str(obj.get("card_id", ""))
                if cid in CARD_INDEX:
                    return cid, str(obj.get("reason", ""))[:300]
            except json.JSONDecodeError:
                pass
        cm = re.search(r'"card_id"\s*:\s*"(\w+)"', text)
        if cm and cm.group(1) in CARD_INDEX:
            rm = re.search(r'"reason"\s*:\s*"([^"]*)', text)
            return cm.group(1), (rm.group(1) if rm else "")[:300]
        return None

    # ------------------------------------------------------------------ select
    @torch.no_grad()
    def select(self, vjepa_tokens: torch.Tensor, state: dict, token: str) -> dict:
        """vjepa_tokens: (T, N, 1024) context visual tokens of ONE scene.

        Sampling (not greedy): greedy decoding collapses onto 1-2 ego-speed
        cards across the whole dataset; temperature sampling restores the
        card-distribution diversity the injection data needs. Seeded per token
        for reproducibility.
        """
        vis = self._pool_visual(vjepa_tokens.to(self.device))
        seed = int(token[:8], 16) if all(c in "0123456789abcdef" for c in token[:8]) \
            else abs(hash(token)) % 2**31
        for attempt in range(2):
            torch.manual_seed(seed + attempt)
            pre, post, offered = self._prompt_embeds(state, retry=attempt > 0, seed=seed)
            seq = torch.cat([pre, vis.to(pre.dtype), post], dim=1)
            out = self.llm.generate(
                inputs_embeds=seq,
                attention_mask=torch.ones(seq.shape[:2], device=self.device, dtype=torch.long),
                max_new_tokens=160, do_sample=True, temperature=0.9, top_p=0.95,
                pad_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True, output_scores=True)
            ans = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
            parsed = self._parse(ans)
            if parsed and parsed[0] in offered:
                gen_ids = out.sequences[0][-len(out.scores):]
                logps = [
                    torch.log_softmax(score[0].float(), dim=-1)[tok].item()
                    for score, tok in zip(out.scores, gen_ids)
                ]
                mean_logprob = float(np.mean(logps)) if logps else float("-inf")
                return {"card_id": parsed[0], "reason": parsed[1],
                        "offered": offered,
                        "source": "qwen" if attempt == 0 else "qwen_retry",
                        "confidence": float(np.exp(mean_logprob)),
                        "mean_logprob": mean_logprob,
                        "generation_len": len(logps)}
        return {"card_id": rule_fallback(state, token), "offered": offered,
                "reason": "fallback: generation unparseable twice", "source": "rule",
                "confidence": 0.0, "mean_logprob": float("-inf"), "generation_len": 0}
