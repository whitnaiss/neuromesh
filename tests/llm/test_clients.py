"""LLM backends without a GPU or a real server: Ollama (fake HTTP), HF adapter (fake model)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from neuromesh.baseline import run_baseline
from neuromesh.contracts import LLMRequest
from neuromesh.graphs import assign_roles, generate_graph
from neuromesh.llm import FaultyMockClient, MockLLMClient, get_profile, make_client
from neuromesh.llm.base import EngineRequest, LLMInfrastructureError
from neuromesh.llm.local_hf import LocalHFClient, load_model_pipeline, split_reasoning
from neuromesh.llm.ollama import OllamaClient
from neuromesh.tasks import TASK_NAMES, get_task


# ---------------------------------------------------------------- fake Ollama server
class FakeOllama(BaseHTTPRequestHandler):
    payloads: list = []
    fail_next = 0
    reply = {"message": {"role": "assistant", "content": '{"messages": {}, "state": {}}'},
             "prompt_eval_count": 120, "eval_count": 15, "done_reason": "stop",
             "total_duration": 2_000_000_000}

    def log_message(self, *args):  # silence the test output
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/version":
            self._send(200, {"version": "0.0-test"})
        elif self.path == "/api/tags":
            self._send(200, {"models": [{"name": "tiny:1b", "digest": "abc123", "size": 10}]})
        else:
            self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.payloads.append(body)
        if FakeOllama.fail_next:
            FakeOllama.fail_next -= 1
            self._send(500, {"error": "boom"})
            return
        self._send(200, FakeOllama.reply)


@pytest.fixture
def ollama():
    FakeOllama.payloads, FakeOllama.fail_next = [], 0
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_ollama_request_and_response_mapping(ollama):
    client = OllamaClient("tiny:1b", ollama, num_ctx=4096, retries=0)
    req = EngineRequest(agent_id=3, messages=[{"role": "user", "content": "hi"}],
                        max_tokens=64, temperature=0.0, seed=7, call_id="r01-n003")
    resp = client.generate([req])[0]
    sent = FakeOllama.payloads[-1]
    assert sent["model"] == "tiny:1b" and sent["stream"] is False
    assert sent["options"] == {"temperature": 0.0, "num_predict": 64, "num_ctx": 4096, "seed": 7}
    assert "think" not in sent  # only sent when a profile asks for it
    assert resp.agent_id == 3 and resp.prompt_tokens == 120 and resp.completion_tokens == 15
    assert resp.finish_reason == "stop" and resp.latency_s == pytest.approx(2.0)
    assert resp.error is None and resp.extra["prompt_chars"] == 2


def test_ollama_length_stop_and_context_overflow(ollama):
    FakeOllama.reply = {**FakeOllama.reply, "done_reason": "length", "prompt_eval_count": 4000}
    try:
        resp = OllamaClient("tiny:1b", ollama, num_ctx=4096, retries=0).generate(
            [LLMRequest(agent_id=0, messages=[{"role": "user", "content": "x"}],
                        max_tokens=200)])[0]
    finally:
        FakeOllama.reply = {**FakeOllama.reply, "done_reason": "stop", "prompt_eval_count": 120}
    assert resp.finish_reason == "length"
    assert "context window full" in resp.error


def test_ollama_retries_server_errors_then_gives_up(ollama, monkeypatch):
    monkeypatch.setattr("neuromesh.llm.ollama.time.sleep", lambda s: None)
    FakeOllama.fail_next = 1
    client = OllamaClient("tiny:1b", ollama, retries=1)
    req = LLMRequest(agent_id=0, messages=[{"role": "user", "content": "x"}])
    assert client.generate([req])[0].error is None  # recovered on the retry
    FakeOllama.fail_next = 5
    with pytest.raises(LLMInfrastructureError, match="HTTP 500"):
        client.generate([req])


def test_ollama_unreachable_is_an_infrastructure_error():
    client = OllamaClient("tiny:1b", "http://127.0.0.1:9", retries=0, timeout_s=2)
    with pytest.raises(LLMInfrastructureError):
        client.generate([LLMRequest(agent_id=0, messages=[{"role": "user", "content": "x"}])])


def test_ollama_describe_requires_the_model_to_be_present(ollama):
    info = OllamaClient("tiny:1b", ollama).describe()
    assert info["weights_id"] == "ollama:tiny:1b@abc123" and info["ollama_version"] == "0.0-test"
    with pytest.raises(LLMInfrastructureError, match="never pulls"):
        OllamaClient("absent:7b", ollama).describe()


# ---------------------------------------------------------------- HF adapter (fake model)
class FakeLocalLLM:
    def __init__(self, outputs, raise_exc=None):
        self.outputs, self.calls, self.raise_exc = list(outputs), [], raise_exc

    def generate_with_stats(self, messages, max_new_tokens=None, **kw):
        self.calls.append(("generate", max_new_tokens, kw))
        if self.raise_exc is not None:
            exc, self.raise_exc = self.raise_exc, None
            raise exc
        return self.outputs.pop(0)

    def continue_with_stats(self, messages, prefix, max_new_tokens, **kw):
        self.calls.append(("continue", max_new_tokens, prefix))
        return self.outputs.pop(0)

    def describe(self):
        return {"repo": "fake/model", "weights_revision": "rev1"}


def out(text, finish="stop", pt=10, ct=5, lat=0.5):
    return {"text": text, "prompt_tokens": pt, "completion_tokens": ct,
            "latency_seconds": lat, "finish_reason": finish}


REQ = EngineRequest(agent_id=1, messages=[{"role": "user", "content": "go"}], max_tokens=100,
                    temperature=0.6, seed=11)


def test_hf_adapter_passes_decoding_and_reports_stats():
    fake = FakeLocalLLM([out('{"messages": {}, "state": {"vote": 1}}')])
    client = LocalHFClient("qwen8", llm=fake)
    resp = client.generate([REQ])[0]
    assert fake.calls[0] == ("generate", 100, {"temperature": 0.6, "top_p": None, "seed": 11})
    assert resp.text.startswith('{"messages"') and resp.finish_reason == "stop"
    assert client.weights_id == "hf:fake/model@rev1"


def test_reasoning_is_split_and_logged():
    fake = FakeLocalLLM([out('Let me think.</think>\n{"messages": {}, "state": {"vote": 0}}')])
    resp = LocalHFClient("deepseek8", llm=fake, reasoning=True).generate([REQ])[0]
    assert resp.text == '{"messages": {}, "state": {"vote": 0}}'
    assert resp.extra["reasoning"] == "Let me think."


def test_reasoning_budget_forces_a_final_answer():
    fake = FakeLocalLLM([out("long reasoning ...", finish="length", ct=100),
                         out('{"messages": {}, "state": {"vote": 1}}', ct=20, lat=0.2)])
    client = LocalHFClient("deepseek8", llm=fake, reasoning=True, answer_budget=64)
    resp = client.generate([REQ])[0]
    assert fake.calls[1][0] == "continue" and fake.calls[1][1] == 64
    assert fake.calls[1][2].endswith("</think>\n\n")
    assert resp.text == '{"messages": {}, "state": {"vote": 1}}'
    assert resp.completion_tokens == 120 and resp.latency_s == pytest.approx(0.7)
    assert resp.extra["forced_answer"] is True and resp.extra["reasoning"] == "long reasoning ..."


def test_unclosed_reasoning_without_budget_has_no_answer():
    fake = FakeLocalLLM([out("thinking forever", finish="length")])
    resp = LocalHFClient("deepseek8", llm=fake, reasoning=True).generate([REQ])[0]
    assert resp.text == "" and resp.extra["reasoning"] == "thinking forever"


def test_cuda_oom_is_a_logged_model_failure_but_other_errors_abort():
    class OutOfMemoryError(RuntimeError):
        pass

    fake = FakeLocalLLM([], raise_exc=OutOfMemoryError("CUDA out of memory"))
    fake.outputs = []
    fake.generate_with_stats = lambda *a, **k: (_ for _ in ()).throw(OutOfMemoryError("oom"))
    resp = LocalHFClient("qwen8", llm=fake).generate([REQ])[0]
    assert resp.error == "CUDA out of memory" and resp.text == ""
    broken = FakeLocalLLM([], raise_exc=ValueError("bad tensor"))
    with pytest.raises(LLMInfrastructureError, match="bad tensor"):
        LocalHFClient("qwen8", llm=broken).generate([REQ])


def test_split_reasoning():
    assert split_reasoning("a</think> b") == ("b", "a")
    assert split_reasoning("<think>x</think>{}") == ("{}", "x")
    assert split_reasoning("{}") == ("{}", None)


# ---------------------------------------------------------------- hpc/model_pipeline.py
def test_model_pipeline_imports_without_torch_and_keeps_its_defaults():
    module = load_model_pipeline()
    assert set(module.MODELS) == {"qwen4", "qwen8", "deepseek8", "moonlight16"}

    class Tok:
        pad_token_id = 0
        eos_token_id = 2

    def bare(name):
        llm = object.__new__(module.LocalLLM)
        llm.name, llm.tokenizer = name, Tok()
        return llm

    # exactly the settings the working Explorer version used
    assert bare("qwen8").generation_settings() == {"max_new_tokens": 150, "do_sample": False}
    assert bare("deepseek8").generation_settings() == {
        "max_new_tokens": 400, "do_sample": True, "temperature": 0.6, "top_p": 0.95}
    assert bare("qwen8").generation_settings(400, temperature=0.0)["do_sample"] is False
    assert bare("deepseek8").generation_settings(1280, 0.6, 0.95)["max_new_tokens"] == 1280


def test_model_pipeline_reports_missing_weights_clearly(tmp_path):
    module = load_model_pipeline()
    with pytest.raises(FileNotFoundError, match="NEUROMESH_MODELS_DIR"):
        module.LocalLLM("qwen8", models_dir=tmp_path)
    with pytest.raises(ValueError):
        module.LocalLLM("gpt5")


# ---------------------------------------------------------------- profiles
def test_profiles_and_guards():
    assert get_profile("qwen8").backend == "hf_local"
    assert get_profile("deepseek8").prompt_style == "reasoning"
    local = get_profile("ollama:qwen2.5:7b")
    assert local.backend == "ollama" and local.model_id == "qwen2.5:7b"
    assert local.dir_name == "ollama-qwen2.5-7b" and local.evidence == "local-small"
    with pytest.raises(KeyError):
        get_profile("gpt-9")
    with pytest.raises(PermissionError, match="approval"):
        make_client(get_profile("moonlight16"))
    assert isinstance(make_client(get_profile("mock")), MockLLMClient)


# ---------------------------------------------------------------- mock clients
@pytest.mark.parametrize("task", TASK_NAMES)
def test_mock_answers_the_track_c_baseline_prompts(task):
    graph = assign_roles(generate_graph("er", 14, seed=0), seed=0)
    instance = get_task(task).make_instance(graph, 0)
    res = run_baseline(instance, MockLLMClient())
    assert res.scores["parse_ok"] == 1.0
    headline = {"fact_propagation": "fidelity", "consensus": "agreement_ratio",
                "aggregation": "exact_accuracy"}[task]
    assert res.scores[headline] == 1.0


def test_faulty_mock_is_deterministic_and_rate_based():
    reqs = [EngineRequest(agent_id=i, messages=[{"role": "user", "content": "hi"}],
                          call_id=f"r01-n{i:03d}") for i in range(200)]
    a = FaultyMockClient(rate=0.25, seed=3).generate(reqs)
    b = FaultyMockClient(rate=0.25, seed=3).generate(reqs)
    assert [r.text for r in a] == [r.text for r in b]
    hit = sum(1 for r in a if r.extra.get("injected_fault"))
    assert 25 <= hit <= 75
    with pytest.raises(ValueError):
        FaultyMockClient(plan={"r01-n000": "nonsense"})


# ---------------------------------------------------------------- batched generation
class FakeBatchLLM(FakeLocalLLM):
    def __init__(self, outputs, batch_fails=False):
        super().__init__(outputs)
        self.batch_calls, self.batch_fails = [], batch_fails

    def generate_batch_with_stats(self, conversations, max_new_tokens=None, **kw):
        self.batch_calls.append((len(conversations), max_new_tokens, kw))
        if self.batch_fails:
            class OutOfMemoryError(RuntimeError):
                pass
            raise OutOfMemoryError("CUDA out of memory")
        return [{**out('{"messages": {}, "state": {"vote": 1}}', ct=7, lat=0.25),
                 "batch_latency_seconds": 1.0, "batch_size": len(conversations)}
                for _ in conversations]


def batch_requests(k=4):
    return [EngineRequest(agent_id=i, messages=[{"role": "user", "content": f"go {i}"}],
                          max_tokens=100, temperature=0.0, seed=i) for i in range(k)]


def test_batch_is_one_gpu_call_and_keeps_order():
    fake = FakeBatchLLM([])
    resps = LocalHFClient("qwen8", llm=fake).generate(batch_requests(4))
    assert len(fake.batch_calls) == 1 and fake.batch_calls[0][:2] == (4, 100)
    assert [r.agent_id for r in resps] == [0, 1, 2, 3]
    assert all(r.extra["batch_size"] == 4 and r.extra["batch_latency_s"] == 1.0 for r in resps)
    assert all(r.latency_s == 0.25 for r in resps)


def test_batch_out_of_memory_falls_back_to_one_at_a_time():
    fake = FakeBatchLLM([out('{"messages": {}, "state": {"vote": 0}}')] * 3, batch_fails=True)
    resps = LocalHFClient("qwen8", llm=fake).generate(batch_requests(3))
    assert len(fake.batch_calls) == 2  # tried twice (OOM retry), then fell back
    assert [c[0] for c in fake.calls] == ["generate"] * 3
    assert all(r.error is None and "batch_size" not in r.extra for r in resps)


def test_single_request_never_uses_the_batch_path():
    fake = FakeBatchLLM([out('{"messages": {}, "state": {"vote": 0}}')])
    LocalHFClient("qwen8", llm=fake).generate(batch_requests(1))
    assert fake.batch_calls == [] and len(fake.calls) == 1
