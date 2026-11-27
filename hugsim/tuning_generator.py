"""Opt-in pretrained Qwen language generation; Stage-1 LoRA stays on for rollout."""
from contextlib import contextmanager


@contextmanager
def base_language_model(model):
    text_model = model.model.language_model
    disable = getattr(text_model, "disable_adapter", None)
    if disable:
        with disable():
            yield
    else:
        yield


def install():
    from arbwam.stage2.engine.risk_generator import RiskGenerator
    if getattr(RiskGenerator, "_hugsim_base_greedy", False):
        return
    original = RiskGenerator.generate
    def generate(self, *args, **kwargs):
        original_generate = self.llm.generate
        responses = []
        def greedy_generate(*a, **kw):
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with base_language_model(self.llm):
                output = original_generate(*a, **kw)
            responses.append(self.tokenizer.decode(output.sequences[0], skip_special_tokens=True))
            return output
        self.llm.generate = greedy_generate
        try:
            result = original(self, *args, **kwargs)
            self.last_audit = {"generation_adapter": "pretrained_base", "sampling": "greedy",
                               "responses": responses}
            return result
        finally:
            self.llm.generate = original_generate
    RiskGenerator.generate = generate
    RiskGenerator._hugsim_base_greedy = True
