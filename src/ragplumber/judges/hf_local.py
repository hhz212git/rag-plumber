"""A local Hugging Face judge (default: Qwen2.5-7B-Instruct in 4-bit). Needs the ``[local-judge]`` extra and a GPU."""

from __future__ import annotations


class HFLocalJudge:
    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        quantize: str | None = "4bit",
        local_dir: str | None = None,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as e:  # pragma: no cover - exercised only with the extra installed
            raise ImportError('the local judge needs: pip install "rag-plumber[local-judge]"') from e

        self._torch = torch
        self.model_id = model
        source = local_dir or model
        kwargs: dict = {"device_map": "auto"}
        if quantize == "4bit" and not local_dir:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        self.tok = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForCausalLM.from_pretrained(source, **kwargs)

    def save(self, path: str) -> None:  # pragma: no cover
        """Save the (quantized) weights so the next session skips the download."""
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    def complete(self, system: str, user: str, max_new_tokens: int = 256) -> str:  # pragma: no cover
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id
            )
        return self.tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
