"""Distill the risk-skill card bank from the fine-grained accident corpus.

Two deterministic steps + one LLM step:
  1. Group: every annotation JSON is assigned to a card family via its
     `short_cause_ground_truth` (109 fixed templates, exact map in skill_cards).
  2. Sample: per card, sample N `causal_process_description` texts.
  3. Distill (Qwen3-VL-8B, text-only): summarize the sampled real descriptions
     into the card's canonical `risk_evolution` + paraphrase variants, so the
     card text is IN-DISTRIBUTION with the corpus (not hand-written). Trigger
     conditions are aggregated from structured fields (key_targets categories /
     intentions, scene stats) — deterministic, no LLM.

Re-running after the corpus is enriched upgrades the bank in place (version+1):
this is the cold-start instance of the Stage-2 evolution loop.

Outputs:
  arbwam_data/skills/skill_bank.json   K cards (the evolvable population)
  arbwam_data/skills/sid_to_card.json  sid -> skill_id

Usage: PYTHONPATH=. python -m arbwam.skills.build_skill_bank [--no-llm]
"""

import argparse
import collections
import json
import re
import os
from pathlib import Path

import numpy as np

from arbwam.skills.skill_cards import SKILL_CARDS, card_of_cause
from arbwam.stage2.engine.qwen_runtime import language_generation

QWEN_PATH = Path(os.environ.get("ARBWAM_QWEN_PATH",
    "public/LLL_DATA/Qwen8b"))

N_SAMPLE_DESC = 12   # causal_process descriptions sampled per card for the LLM
N_VARIANTS = 6       # paraphrase variants per card

DISTILL_PROMPT = """You are building a taxonomy of driving-risk skills. Below are {n} real causal process descriptions of accidents that all share the same underlying risk pattern: "{cause_family}".

{descriptions}

Write the canonical description of this risk pattern: how the risk emerges and evolves into an accident. Requirements:
- 2-4 sentences, present tense, same style and vocabulary as the examples above.
- Describe the TYPE of risk evolution (the pattern shared by all examples), not any single example's specifics. Refer to actors generically (e.g. "another vehicle", "the ego vehicle", "a pedestrian").
- Cover: what the hazardous actor does, how the conflict with the ego vehicle's path develops, and why the time or space to react runs out.

Output only the description, no preamble."""

VARIANT_PROMPT = """Rewrite the following driving-risk description {k} times. Keep the exact same meaning, actors and causal structure; vary the wording and sentence structure. Same length and style.

Description: {canonical}

Output exactly {k} rewrites, one per line, numbered 1. to {k}.."""


# ---------------------------------------------------------------- grouping
def assign_cards(anno_dir: Path) -> "tuple[dict, dict]":
    """Return sid -> skill_id and skill_id -> list of annotation dicts."""
    sid_to_card, members = {}, collections.defaultdict(list)
    unmapped = collections.Counter()
    for f in sorted(anno_dir.glob("*.json")):
        anno = json.loads(f.read_text())
        cause = anno.get("basic_info", {}).get("short_cause_ground_truth", "").strip()
        card = card_of_cause(cause)
        if card is None:
            unmapped[cause] += 1
            continue
        sid_to_card[f.stem] = card
        members[card].append(anno)
    if unmapped:
        for c, n in unmapped.most_common():
            print(f"UNMAPPED ({n}): {c}")
        raise SystemExit(f"{sum(unmapped.values())} annotations with unmapped causes")
    return sid_to_card, members


def aggregate_trigger(annos: list) -> dict:
    """Deterministic trigger summary from structured fields (top actor
    categories+intentions of non-ego key targets, top scene/linear labels)."""
    cats, intents, scenes = collections.Counter(), collections.Counter(), collections.Counter()
    for a in annos:
        for kt in a.get("key_targets", []):
            if kt.get("id") == "ego_vehicle":
                continue
            if kt.get("category"):
                cats[kt["category"]] += 1
            if kt.get("intention"):
                intents[kt["intention"]] += 1
        bi = a.get("basic_info", {})
        s = ", ".join(x for x in (bi.get("scene", ""), bi.get("linear", "")) if x)
        if s:
            scenes[s] += 1
    n = max(1, len(annos))
    top = lambda c, k, thr=0.1: [x for x, m in c.most_common(k) if m / n >= thr]
    return {"required_agents": top(cats, 3), "agent_intentions": top(intents, 4),
            "typical_scenes": top(scenes, 4)}


# ---------------------------------------------------------------- LLM distill
class QwenText:
    """Frozen Qwen3-VL-8B, used text-only for memory reflection."""

    def __init__(self, path=None, device="cuda"):
        import torch
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
        self.path = str(path or QWEN_PATH)
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.path, dtype=torch.bfloat16, trust_remote_code=True)
        del self.model.model.visual
        self.model.to(device)
        self.model.requires_grad_(False)
        self.model.eval()

    @classmethod
    def from_model(cls, model, tokenizer, path=None):
        """Reuse the frozen RGA model for synchronous ARA, without another 8B copy."""
        instance = cls.__new__(cls)
        instance.model = model
        instance.tok = tokenizer
        instance.path = str(path or QWEN_PATH)
        return instance

    def chat_batch(self, prompts: list[str], max_new: int = 256) -> list[str]:
        """Independent greedy requests, left-padded; no cross-example memory state."""
        import torch
        if not prompts:
            return []
        texts = [self.tok.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True) for prompt in prompts]
        old_side = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            inputs = self.tok(texts, padding=True, add_special_tokens=False,
                              return_tensors="pt").to(self.model.device)
        finally:
            self.tok.padding_side = old_side
        with torch.inference_mode(), language_generation(self.model):
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                temperature=None, top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(row[inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                for row in out]

    def chat(self, prompt: str, max_new: int = 512, max_new_tokens=None) -> str:
        import torch
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt").to(self.model.device)
        with torch.no_grad(), language_generation(self.model):
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids),
                                      max_new_tokens=max_new_tokens or max_new, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def parse_numbered(text: str, k: int) -> list:
    lines = [re.sub(r"^\s*\d+[\.\)]\s*", "", ln).strip()
             for ln in text.splitlines() if re.match(r"^\s*\d+[\.\)]", ln)]
    return [ln for ln in lines if len(ln) > 40][:k]


def distill_card(llm: "QwenText", card: dict, annos: list, rng) -> dict:
    """Fill risk_evolution + variants from the card's member corpus."""
    descs = [a.get("fine_grained_text", {}).get("causal_process_description", "").strip()
             for a in annos]
    descs = [d for d in descs if len(d) > 80]
    if not descs:  # corpus lacks fine-grained text for this card -> keep seed text
        print(f"  [{card['skill_id']}] no fine-grained corpus, keeping seed text")
        return card
    pick = [descs[i] for i in rng.choice(len(descs), min(N_SAMPLE_DESC, len(descs)),
                                         replace=False)]
    joined = "\n\n".join(f"Example {i+1}: {d}" for i, d in enumerate(pick))
    canonical = llm.chat(DISTILL_PROMPT.format(
        n=len(pick), cause_family=card["skill_id"].replace("_", " "),
        descriptions=joined), max_new=256)
    variants = parse_numbered(
        llm.chat(VARIANT_PROMPT.format(k=N_VARIANTS, canonical=canonical), max_new=768),
        N_VARIANTS)
    if canonical and len(canonical) > 60:
        card["risk_evolution"] = canonical
        if len(variants) >= 3:
            card["variants"] = variants
        else:
            print(f"  [{card['skill_id']}] variant parse thin ({len(variants)}), keeping seed variants")
    else:
        print(f"  [{card['skill_id']}] distill output too short, keeping seed text")
    return card


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno-dir", default="arbwam_data/anno")
    ap.add_argument("--out-dir", default="arbwam_data/skills")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip Qwen distillation, keep seed card texts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sid_to_card, members = assign_cards(Path(args.anno_dir))
    rng = np.random.default_rng(args.seed)

    cards = [json.loads(json.dumps(c)) for c in SKILL_CARDS]  # deep copy of seeds
    llm = None if args.no_llm else QwenText()
    for card in cards:
        annos = members.get(card["skill_id"], [])
        card["trigger"] = {**card["trigger"], **aggregate_trigger(annos)} if annos \
            else card["trigger"]
        card["n_members"] = len(annos)
        if llm is not None and annos:
            print(f"distilling {card['skill_id']} ({len(annos)} members)...")
            distill_card(llm, card, annos, rng)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "skill_bank.json").write_text(json.dumps(
        {"version": 1, "distilled": not args.no_llm, "cards": cards},
        indent=2, ensure_ascii=False))
    (out / "sid_to_card.json").write_text(json.dumps(sid_to_card, indent=2))

    per = collections.Counter(sid_to_card.values())
    print(f"\n{len(sid_to_card)} sids -> {len(per)} / {len(cards)} cards; bank at {out/'skill_bank.json'}")
    for c, n in per.most_common():
        print(f"  {n:5d}  {c}")


if __name__ == "__main__":
    main()
