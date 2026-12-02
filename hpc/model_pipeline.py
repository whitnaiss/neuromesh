"""One local model, selected by name; share it across your simulated agents.

Usage (inside a Slurm GPU allocation):
    from model_pipeline import LocalLLM
    llm = LocalLLM("qwen8")  # or qwen4, deepseek8, moonlight16
    answer = llm.generate([{"role": "user", "content": "Hello"}])
    record = llm.generate_with_stats([{"role": "user", "content": "Hello"}])

The calling program owns each agent's conversation history. Nothing is served over HTTP.
This file is deliberately standalone (torch + transformers only) so the scripts in hpc/
keep working without the neuromesh package. The scientific runner wraps it through
neuromesh.llm.local_hf.

Model weights are read from hpc/models/<name>/ by default; set NEUROMESH_MODELS_DIR (or
pass models_dir=) to use weights stored elsewhere, e.g. another checkout's hpc/models.
"""
import os
from pathlib import Path
from time import perf_counter

# Names are intentionally short so teammates can change models easily.
MODELS = {
    "qwen4": "Qwen/Qwen3-4B",
    "qwen8": "Qwen/Qwen3-8B",                      # tested on Explorer L40S
    "deepseek8": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "moonlight16": "moonshotai/Moonlight-16B-A3B-Instruct",
}
ROOT = Path(__file__).resolve().parent


def default_models_dir():
    """hpc/models next to this file, unless NEUROMESH_MODELS_DIR points elsewhere."""
    return Path(os.environ.get("NEUROMESH_MODELS_DIR") or (ROOT / "models"))


class LocalLLM:
    def __init__(self, model_name="qwen8", models_dir=None):
        if model_name not in MODELS:
            raise ValueError(f"Choose one of: {', '.join(MODELS)}")
        self.models_dir = Path(models_dir) if models_dir else default_models_dir()
        model_dir = self.models_dir / model_name
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Model not downloaded: {model_name} (looked in {model_dir}). "
                f"Run MODEL={model_name} sbatch setup.sbatch, or set NEUROMESH_MODELS_DIR "
                "to the folder that already holds it"
            )

        # Import the large libraries only when actually loading a model.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU. Start this from a Slurm GPU job: sbatch run.sbatch")

        self.torch = torch
        self.name = model_name
        self.model_dir = model_dir
        custom_code = model_name == "moonlight16"
        print(f"Loading {MODELS[model_name]} from {model_dir}...", flush=True)
        # Moonlight's custom Python code is supplied by the model publisher.
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), trust_remote_code=custom_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            device_map="cuda:0",
            low_cpu_mem_usage=True,
            trust_remote_code=custom_code,
        )
        self.model.eval()
        print(f"Ready on {torch.cuda.get_device_name(0)}", flush=True)

    def generate(self, messages, max_new_tokens=None):
        """Backwards-compatible text-only call for teammates' existing code."""
        return self.generate_with_stats(messages, max_new_tokens)["text"]

    def generate_with_stats(self, messages, max_new_tokens=None, *, temperature=None,
                            top_p=None, seed=None):
        """Run one inference; include actual prompt/completion token counts and latency.

        Count generated tokens from IDs (including EOS), rather than retokenizing
        the decoded text. This includes DeepSeek reasoning tokens if generated.
        Optional keyword arguments override the per-model decoding defaults;
        ``seed`` makes a sampled generation reproducible. ``finish_reason`` is
        "length" when the token limit cut the reply off, else "stop".
        """
        if not messages:
            raise ValueError("messages cannot be empty")
        prepared = self._prepare_messages(messages)
        settings = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if self.name in ("qwen4", "qwen8"):
            settings["enable_thinking"] = False

        inputs = self.tokenizer.apply_chat_template(prepared, **settings).to("cuda")
        return self._run(inputs, self._limit(max_new_tokens), temperature, top_p, seed)

    def continue_with_stats(self, messages, assistant_prefix, max_new_tokens, *,
                            temperature=None, top_p=None, seed=None):
        """Continue an assistant turn that already starts with ``assistant_prefix``.

        Used to force a final answer after a reasoning model's ``</think>`` when its
        reasoning used the whole token budget.
        """
        settings = {"tokenize": False, "add_generation_prompt": True}
        if self.name in ("qwen4", "qwen8"):
            settings["enable_thinking"] = False
        text = self.tokenizer.apply_chat_template(self._prepare_messages(messages), **settings)
        inputs = self.tokenizer(
            text + assistant_prefix, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        return self._run(inputs, self._limit(max_new_tokens), temperature, top_p, seed)

    def generate_batch_with_stats(self, conversations, max_new_tokens=None, *, temperature=None,
                                  top_p=None, seed=None):
        """Answer several independent conversations in one GPU call (left padding).

        Returns one dict per conversation, like generate_with_stats. ``latency_seconds`` is
        the batch time shared equally; ``batch_latency_seconds`` is the whole batch. Greedy
        results can differ slightly from one-at-a-time generation, because padding changes
        the floating-point arithmetic; use one batch size for a whole study.
        """
        if not conversations:
            return []
        settings = {"tokenize": False, "add_generation_prompt": True}
        if self.name in ("qwen4", "qwen8"):
            settings["enable_thinking"] = False
        texts = [self.tokenizer.apply_chat_template(self._prepare_messages(m), **settings)
                 for m in conversations]
        tokenizer = self.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        side, tokenizer.padding_side = tokenizer.padding_side, "left"
        try:
            inputs = tokenizer(texts, return_tensors="pt", padding=True,
                               add_special_tokens=False).to("cuda")
        finally:
            tokenizer.padding_side = side
        limit = self._limit(max_new_tokens)
        generation = self._generation(limit, temperature, top_p)
        generation["pad_token_id"] = tokenizer.pad_token_id
        if generation["do_sample"] and seed is not None:
            self.torch.manual_seed(int(seed))
        width = int(inputs["input_ids"].shape[-1])
        started = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        self.torch.cuda.synchronize()
        latency = perf_counter() - started
        eos_ids = self._eos_ids()
        results = []
        for i in range(len(texts)):
            ids = output[i][width:].tolist()
            end = next((j + 1 for j, token in enumerate(ids) if token in eos_ids), len(ids))
            ids = ids[:end]  # everything after the first end token is padding
            finish = "stop" if ids and ids[-1] in eos_ids else (
                "length" if len(ids) >= limit else "stop")
            results.append({
                "text": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                "prompt_tokens": int(inputs["attention_mask"][i].sum()),
                "completion_tokens": len(ids),
                "latency_seconds": round(latency / len(texts), 3),
                "batch_latency_seconds": round(latency, 3),
                "batch_size": len(texts),
                "finish_reason": finish,
            })
        return results

    def generation_settings(self, max_new_tokens=None, temperature=None, top_p=None):
        """The decoding settings a call would use (for experiment logs)."""
        settings = self._generation(self._limit(max_new_tokens), temperature, top_p)
        settings.pop("pad_token_id", None)
        return settings

    def describe(self):
        """Model, weights and software identity for experiment provenance."""
        import transformers
        return {
            "model_name": self.name,
            "repo": MODELS[self.name],
            "model_dir": str(self.model_dir),
            "weights_revision": self._weights_revision(),
            "torch": self.torch.__version__,
            "transformers": transformers.__version__,
            "cuda": self.torch.version.cuda,
            "gpu": self.torch.cuda.get_device_name(0),
            "dtype": "bfloat16",
        }

    # ------------------------------------------------------------------ internals
    def _limit(self, max_new_tokens):
        if max_new_tokens is not None:
            return max_new_tokens
        return 400 if self.name == "deepseek8" else 150

    def _generation(self, limit, temperature, top_p):
        # DeepSeek-R1 uses sampled reasoning; Qwen remains deterministic.
        sample = self.name == "deepseek8" if temperature is None else temperature > 0
        generation = {"max_new_tokens": limit, "do_sample": sample}
        if sample:
            generation["temperature"] = 0.6 if temperature is None else temperature
            if top_p is not None or self.name == "deepseek8":
                generation["top_p"] = 0.95 if top_p is None else top_p
        if self.tokenizer.pad_token_id is not None:
            generation["pad_token_id"] = self.tokenizer.pad_token_id
        return generation

    def _run(self, inputs, limit, temperature, top_p, seed):
        generation = self._generation(limit, temperature, top_p)
        if generation["do_sample"] and seed is not None:
            self.torch.manual_seed(int(seed))
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        started = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        self.torch.cuda.synchronize()  # Record completed GPU work, not just launch time.
        latency_seconds = perf_counter() - started
        new_ids = output[0][prompt_tokens:]
        return {
            "text": self.tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(new_ids.shape[-1]),
            "latency_seconds": round(latency_seconds, 3),
            "finish_reason": self._finish_reason(new_ids, limit),
        }

    def _eos_ids(self):
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        eos_ids.add(self.tokenizer.eos_token_id)
        eos_ids.discard(None)
        return eos_ids

    def _finish_reason(self, new_ids, limit):
        if len(new_ids) and int(new_ids[-1]) in self._eos_ids():
            return "stop"
        return "length" if len(new_ids) >= limit else "stop"

    def _weights_revision(self):
        meta = self.model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
        if meta.is_file():
            first = meta.read_text(encoding="utf-8").splitlines()[:1]
            if first and first[0].strip():
                return first[0].strip()
        import hashlib
        digest = hashlib.sha256((self.model_dir / "config.json").read_bytes()).hexdigest()
        return f"config-sha256:{digest[:16]}"

    def _prepare_messages(self, messages):
        # DeepSeek-R1 authors recommend instructions in the user prompt,
        # rather than a separate 'system' message. Don't mutate caller history.
        copied = [dict(message) for message in messages]
        if self.name != "deepseek8":
            return copied
        instructions = "\n".join(
            message["content"] for message in copied if message["role"] == "system"
        )
        conversation = [m for m in copied if m["role"] != "system"]
        if instructions and conversation and conversation[0]["role"] == "user":
            conversation[0]["content"] = (
                f"Instructions: {instructions}\n\n{conversation[0]['content']}"
            )
        return conversation
