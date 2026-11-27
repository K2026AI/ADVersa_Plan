"""Agent1 — abductive risk generator (PLAN §3 Phase B; replaces card selection).

Where the old CardSelector chose 1-of-25 fixed cards, Agent1 performs *abduction*:
reading the projected V-JEPA scene tokens (single visual entry point, pixels never
re-encoded), it hypothesises the single most plausible grounded risk as an open
(actor, intention, region) triple drawn from the corpus vocabulary, plus a short
natural-language hypothesis. That triple is the key every RiskSkillBank consumes:

    generator = RiskGenerator(stage1_ckpt=..., corpus=corpus)
    bank = InstanceBank(corpus, abductor=generator.abductor)  # or Prototype / Codebook
    skill = bank.abduce(scene_feats, state)                   # Agent1 runs inside

The generator is frozen Qwen (same weights as Stage-1 SkillAgent, vis_proj loaded
from the Stage-1 ckpt). It never trains here — the abduced key/text feeds Agent2's
frozen rollout; only Stage-1 LoRA + planner train downstream, and risk tokens stay
detached from the planner (PLAN §4.5 red line).

The abductor is deliberately a plain callable with the signature the banks expect,
so it can be swapped for the deterministic corpus prior in offline runs.
"""

from __future__ import annotations

import json
import re
import hashlib
import os

import numpy as np
import torch
import torch.nn as nn

from arbwam.models.skill_agent import QWEN_PATH
from arbwam.skills.corpus import AccidentCorpus, parse_bbox, bbox_center
from arbwam.stage2.engine.qwen_runtime import (
    attach_stage1_skill_lora, load_stage1_vis_proj, language_generation)

N_VISUAL = 64
N_CHOICES = int(os.environ.get("ARBWAM_RGA_MAX_CHOICES", "0"))  # 0: all grounded keys
_VIS_MARKER = "<<VISUAL_SCENE>>"

_SYSTEM = (
    "You are a driving-risk analyst performing abduction: from the current scene, "
    "infer the ONE most plausible hidden hazard that could develop into an accident. "
    "The user message begins with embedded visual features of the scene, then the "
    "ego state and a list of candidate hazard keys of the form 'actor: intention'. "
    "Pick the single key that best matches a real hazard latent in THIS scene (do "
    "not default to ego speed), and briefly say where it is and why. Reply with one "
    "JSON object with keys: key (copied verbatim from the list), "
    "region (one of: left, right, ahead, near-left, near-right), and reason (under "
    "15 words, grounded in the scene), context (scene, linear, weather, light "
    "using the provided vocabularies; omit fields not observable), and "
    "behavior_precursor (copy a supported cause for the selected key, or omit "
    "if none fits). Never infer unseen road geometry. No other text."
)
_RETRY_SUFFIX = ("\nYour previous answer could not be parsed. Reply with EXACTLY one "
                 "JSON object; key must be copied verbatim from the list.")

_REGION_XY = {
    "left": (0.2, 0.5), "right": (0.8, 0.5), "ahead": (0.5, 0.5),
    "near-left": (0.3, 0.7), "near-right": (0.7, 0.7),
}


class RiskGenerator(nn.Module):
    """Frozen Qwen3-VL abductor over projected V-JEPA tokens."""

    def __init__(self, corpus: AccidentCorpus, stage1_ckpt: "dict | None" = None,
                 device: str = "cuda", min_count: int = 1, shared_skill_agent=None):
        super().__init__()
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        self.corpus = corpus
        self.keys = corpus.actor_intention_vocab(min_count=min_count)   # frequency order
        self._key_set = {f"{a}: {i}" for a, i in self.keys}
        self.context_vocab = {field: sorted({getattr(r, field) for r in corpus.records
                                             if getattr(r, field)})
                              for field in ("scene", "linear", "weather", "light")}
        self.causes = {key: sorted({r.short_cause for r in corpus.by_actor_intention[key]
                                    if r.short_cause}) for key in self.keys}

        if shared_skill_agent is not None:
            self.tokenizer = shared_skill_agent.tokenizer
            self.llm = shared_skill_agent.shared_generator(device)
            self.h = shared_skill_agent.h
            self.vis_proj = shared_skill_agent.vis_proj
            self.stage1_lora_loaded = shared_skill_agent.lora
            self.vis_proj_loaded = True
            self.to(device)
            self.device = device
            return

        self.tokenizer = AutoTokenizer.from_pretrained(str(QWEN_PATH), trust_remote_code=True)
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            str(QWEN_PATH), dtype=torch.bfloat16, trust_remote_code=True)
        del full.model.visual
        self.llm = full
        self.h = getattr(full.config, "text_config", full.config).hidden_size
        for p in self.llm.parameters():
            p.requires_grad = False
        self.stage1_lora_loaded = attach_stage1_skill_lora(
            self.llm, stage1_ckpt)
        for p in self.llm.parameters():
            p.requires_grad = False
        self.llm.eval()

        self.vis_proj = nn.Sequential(
            nn.Linear(1024, self.h), nn.GELU(), nn.Linear(self.h, self.h)).to(torch.bfloat16)
        self.vis_proj_loaded = load_stage1_vis_proj(self.vis_proj, stage1_ckpt)
        self.to(device)
        self.device = device

    # ------------------------------------------------------------------ prompt
    def _catalog(self, order) -> str:
        return "\n".join(f"- {self.keys[i][0]}: {self.keys[i][1]} | supported causes: "
                         + json.dumps(self.causes[self.keys[i]]) for i in order)

    def _prompt_embeds(self, state: dict, retry: bool, seed: int):
        order = np.random.default_rng(seed).permutation(len(self.keys))
        if N_CHOICES > 0:
            order = order[:N_CHOICES]
        order = order.tolist()
        offered = [f"{self.keys[i][0]}: {self.keys[i][1]}" for i in order]
        user = (f"{_VIS_MARKER}\nEgo state: speed={state.get('speed_mps', 0.0)} m/s, "
                f"command={state.get('driving_command', 'unknown')}.\n"
                f"Observable context vocabularies: {json.dumps(self.context_vocab)}.\n"
                f"Candidate hazard keys:\n{self._catalog(order)}"
                f"{_RETRY_SUFFIX if retry else ''}")
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        pre, post = text.split(_VIS_MARKER)
        embed = self.llm.get_input_embeddings()
        ids = lambda s: self.tokenizer(s, return_tensors="pt",
                                       add_special_tokens=False).input_ids.to(self.device)
        return embed(ids(pre)), embed(ids(post)), offered

    def _pool_visual(self, vjepa_tokens: torch.Tensor) -> torch.Tensor:
        flat = vjepa_tokens.reshape(-1, vjepa_tokens.shape[-1])
        idx = torch.linspace(0, flat.shape[0] - 1, N_VISUAL, device=flat.device).long()
        return self.vis_proj(flat[idx][None].to(torch.bfloat16))

    def _parse(self, text: str):
        obj = None
        decoder = json.JSONDecoder()
        for start, char in enumerate(text):
            if char != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(text[start:])
                if isinstance(parsed, dict) and "key" in parsed:
                    obj = parsed
                    break
            except json.JSONDecodeError:
                continue
        if obj is None:
            km = re.search(r'"key"\s*:\s*"([^"]+)"', text)
            if not km:
                return None
            obj = {"key": km.group(1)}
            rg = re.search(r'"region"\s*:\s*"([^"]+)"', text)
            rs = re.search(r'"reason"\s*:\s*"([^"]*)', text)
            if rg:
                obj["region"] = rg.group(1)
            if rs:
                obj["reason"] = rs.group(1)
        key = str(obj.get("key", "")).strip()
        if key not in self._key_set:
            return None
        return obj

    # ------------------------------------------------------------------ abduce
    @torch.no_grad()
    def generate(self, scene_feats: torch.Tensor, state: dict,
                 token: "str | None" = None) -> dict:
        """scene_feats: (T, N, 1024) OR (N, 1024) context tokens of ONE scene.
        Returns {actor, intention, region, reason, source, confidence}."""
        if scene_feats.dim() == 2:
            scene_feats = scene_feats[None]
        vis = self._pool_visual(scene_feats.to(self.device))
        tok = str(token or "0")
        seed = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16) % 2**31
        self.last_audit = {"generation_adapter": "pretrained_base", "responses": []}
        for attempt in range(2):
            torch.manual_seed(seed + attempt)
            pre, post, offered = self._prompt_embeds(state, retry=attempt > 0, seed=seed)
            seq = torch.cat([pre, vis.to(pre.dtype), post], dim=1)
            with language_generation(self.llm):
                out = self.llm.generate(
                    inputs_embeds=seq,
                    attention_mask=torch.ones(seq.shape[:2], device=self.device, dtype=torch.long),
                    max_new_tokens=192, do_sample=False, temperature=None, top_p=None, top_k=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=True, output_scores=True)
            ans = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
            self.last_audit["responses"].append(ans)
            obj = self._parse(ans)
            if obj and obj["key"] in offered:
                actor, intention = obj["key"].split(":", 1)
                gen_ids = out.sequences[0][-len(out.scores):]
                logps = [torch.log_softmax(s[0].float(), -1)[t].item()
                         for s, t in zip(out.scores, gen_ids)]
                mlp = float(np.mean(logps)) if logps else float("-inf")
                context = obj.get("context") or {}
                context = {field: value for field, value in context.items()
                           if field in self.context_vocab and value in self.context_vocab[field]} \
                    if isinstance(context, dict) else {}
                key = (actor.strip(), intention.strip())
                precursor = obj.get("behavior_precursor", "")
                return {"actor": actor.strip(), "intention": intention.strip(),
                        "region": obj.get("region") if obj.get("region") in _REGION_XY else "ahead",
                        "reason": str(obj.get("reason", ""))[:300],
                        "context": context,
                        "behavior_precursor": precursor if precursor in self.causes[key] else "",
                        "source": "qwen" if attempt == 0 else "qwen_retry",
                        "confidence": float(np.exp(mlp))}
        actor, intention = self.corpus.fallback_propose(state)
        return {"actor": actor, "intention": intention, "region": "ahead",
                "reason": "fallback: abduction unparseable twice",
                "source": "rule", "confidence": 0.0}

    # -- adapter to the bank abductor signature ------------------------------
    def abductor(self, scene_feats, state, token: "str | None" = None):
        """Callable matching RiskSkillBank.abduce's expected proposer:
        returns (actor, intention, region_xy, hypothesis_text)."""
        g = self.generate(scene_feats, state, token=token)
        region_xy = _REGION_XY.get(g["region"], (0.5, 0.5))
        self.last = g   # archived for Agent3 (reason trail)
        return (g["actor"], g["intention"], region_xy, None)
