"""Risk-skill agent: Qwen3-VL-8B reads the V-JEPA visual tokens (projected, no
re-encoding of pixels) together with candidate skill text and emits a continuous
skill representation used to condition the predictor.

Pipeline (single visual entry point):
    frames -> V-JEPA2 ViT -> visual tokens (1024-d)  [the ONLY visual encoder]
                                   |
                        proj 1024 -> Qwen hidden (auto from config, 4096 for 8B)
                                   |
    [skill text tokens] + [projected visual tokens] -> Qwen LLM (frozen + LoRA)
                                   |
                        last-token hidden -> proj -> skill tokens (d=256)

The Qwen backbone stays frozen; only the visual projection, LoRA adapters and the
output projection train. In Stage-2 the same forward runs on new observations, so
changing the observation changes the skill representation online (self-evolving).
"""

import os
from pathlib import Path

import torch
import torch.nn as nn

# Resolved from the environment so a checkpoint and its skill agent can never
# silently disagree about which backbone produced them: the Stage-1 checkpoint
# stores the hidden size its Qwen model used, and loading it against a
# differently-sized backbone fails deep inside load_state_dict with a wall of
# shape mismatches. Override with ARBWAM_QWEN_PATH (e.g. to point back at the
# 2B weights that ckpt_e45.pt was trained with).
QWEN_PATH = Path(os.environ.get(
    "ARBWAM_QWEN_PATH", "public/LLL_DATA/Qwen8b"))


class SkillAgent(nn.Module):
    def __init__(self, vjepa_dim: int = 1024, d: int = 256, n_skill_tokens: int = 4,
                 n_visual_keep: int = 64, lora: "dict | None" = None,
                 max_text_len: int = 384,
                 instruction: str = "Identify which risk-skill this driving scene matches."):
        super().__init__()
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        self.tokenizer = AutoTokenizer.from_pretrained(str(QWEN_PATH), trust_remote_code=True)
        # load via the top-level CausalLM so the pretrained language_model weights
        # (prefixed model.language_model.* in the checkpoint) actually load
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            str(QWEN_PATH), dtype=torch.bfloat16, trust_remote_code=True)
        del full.model.visual   # pixels are never re-encoded; drop the unused ViT
        # Keep a nonregistered generation wrapper; Stage1 state-dict keys stay
        # unchanged, while RGA and defense share this exact 8B language model.
        object.__setattr__(self, "generation_model", full)
        full.lm_head.requires_grad_(False)
        self.llm = full.model.language_model
        self.embed_tokens = self.llm.get_input_embeddings()
        self.h = self.llm.config.hidden_size            # 4096 for 8B (auto from config)
        for p in self.llm.parameters():
            p.requires_grad = False
        if lora and lora.get("grad_checkpoint", True):
            self.llm.gradient_checkpointing_enable()
            self.llm.enable_input_require_grads()  # let checkpointed activations carry grad to adapters

        self.lora = bool(lora and lora.get("enable"))
        if self.lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=lora.get("r", 8), lora_alpha=lora.get("alpha", 16),
                lora_dropout=lora.get("dropout", 0.05),
                target_modules=list(lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
                bias="none",
            )
            self.llm = get_peft_model(self.llm, cfg)

        full.model.language_model = self.llm

        self.n_visual_keep = n_visual_keep
        self.n_skill_tokens = n_skill_tokens
        self.max_text_len = max_text_len
        # new modules match the LLM dtype (bf16) so injected embeds are homogeneous
        self.vis_proj = nn.Sequential(nn.Linear(vjepa_dim, self.h), nn.GELU(), nn.Linear(self.h, self.h)).to(torch.bfloat16)
        self.query = nn.Parameter(torch.randn(1, n_skill_tokens, self.h, dtype=torch.bfloat16) * 0.02)
        self.out_proj = nn.Linear(self.h, d)  # fp32 output head
        self.null_skill = nn.Parameter(torch.randn(1, n_skill_tokens, d) * 0.02)
        self.instruction = instruction
        self._text_cache = {}  # tokenized candidate texts per worker

    # ------------------------------------------------------------------ helpers
    def _text_embeds(self, texts: list, device) -> "tuple[torch.Tensor, torch.Tensor]":
        """Embed candidate skill texts -> (B, L, h) padded + (B, L) mask.

        max_length must cover the WHOLE grounded hypothesis.  The text actually
        fed here is ``Grounded.to_text()`` ("Risk: a X may Y on Z. <causal>
        Prevention: <prevention>"), optionally suffixed with an
        "Involved:/Scene:" binding -- measured on 600 annotations: p50 160,
        p90 201, p99 231, max 258 tokens.  At the old cap of 64, 99.1% of
        samples were truncated; because the binding is appended LAST it was
        lost almost always, and the cut tail was exactly the collision outcome
        / gaze evidence / ground-truth cause.  384 covers the observed max with
        margin (Qwen max_position_embeddings = 262144).
        """
        toks = self.tokenizer(texts, return_tensors="pt", padding=True,
                              truncation=True, max_length=self.max_text_len).to(device)
        with torch.no_grad():
            emb = self.embed_tokens(toks.input_ids)
        return emb, toks.attention_mask

    def _pool_visual(self, vis: torch.Tensor) -> torch.Tensor:
        """(B, T, N, C) V-JEPA tokens -> (B, n_visual_keep, C) via uniform subsample."""
        B, T, N, C = vis.shape
        flat = vis.reshape(B, T * N, C)
        idx = torch.linspace(0, T * N - 1, self.n_visual_keep, device=vis.device).long()
        return flat[:, idx]

    # ------------------------------------------------------------------ forward
    def forward(self, vjepa_tokens: torch.Tensor, texts: list,
                drop_mask: "torch.Tensor | None" = None,
                cond_embed: "torch.Tensor | None" = None) -> torch.Tensor:
        """
        vjepa_tokens: (B, T, N, 1024) context visual tokens (already LoRA-adapted)
        texts:        list[str] length B — candidate skill / cause text per sample
        drop_mask:    (B,) bool — True -> return learned null skill (unconditional)
        cond_embed:   (B, n_skill, d) OR (B, n_skill, h) direct condition, bypasses
                      Qwen text forward (codebook path). If d-dim it is used as the
                      skill tokens directly; if h-dim it is projected by out_proj.
                      When given, `texts` is ignored (may be dummy).
        returns:      (B, n_skill_tokens, d) skill condition tokens
        """
        device = vjepa_tokens.device
        B = vjepa_tokens.shape[0]

        if cond_embed is not None:
            # Codebook bypass: no Qwen text forward. Accept either output-space
            # (d) tokens directly, or hidden-space (h) tokens to be projected.
            ce = cond_embed.to(device)
            if ce.shape[-1] == self.h:
                skill = self.out_proj(ce.float())
            else:
                skill = ce.float()
            if skill.shape[1] != self.n_skill_tokens:
                raise ValueError(
                    f"cond_embed has {skill.shape[1]} tokens, expected {self.n_skill_tokens}")
            if drop_mask is not None:
                skill = torch.where(drop_mask.view(B, 1, 1),
                                    self.null_skill.expand(B, -1, -1).to(skill.dtype), skill)
            return skill

        vis = self.vis_proj(self._pool_visual(vjepa_tokens).to(torch.bfloat16))  # (B, n_keep, h)
        txt_emb, txt_mask = self._text_embeds(texts, device)           # (B, L, h), (B, L)
        txt_emb = txt_emb.to(vis.dtype)
        q = self.query.expand(B, -1, -1)                              # (B, n_skill, h)

        seq = torch.cat([txt_emb, vis, q], dim=1)                      # (B, L+n_keep+n_skill, h)
        vis_mask = torch.ones(B, vis.shape[1] + q.shape[1], device=device, dtype=txt_mask.dtype)
        attn = torch.cat([txt_mask, vis_mask], dim=1)                  # (B, S)

        out = self.llm(inputs_embeds=seq, attention_mask=attn).last_hidden_state
        skill_h = out[:, -self.n_skill_tokens:]                        # (B, n_skill, h)
        skill = self.out_proj(skill_h.float())                        # (B, n_skill, d)

        if drop_mask is not None:
            skill = torch.where(drop_mask.view(B, 1, 1),
                                self.null_skill.expand(B, -1, -1).to(skill.dtype), skill)
        return skill

    @property
    def n_tokens(self) -> int:
        return self.n_skill_tokens

    def shared_generator(self, device):
        full = self.generation_model
        full.lm_head.to(device)
        full.requires_grad_(False)
        full.eval()
        return full
