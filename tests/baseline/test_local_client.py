"""Baseline with an in-process model (Explorer's LocalLLM) and aggregation calibration."""

from __future__ import annotations

import csv
import json

import pytest

from neuromesh.baseline import run_baseline
from neuromesh.baseline.__main__ import main as baseline_cli
from neuromesh.baseline.local_client import GenerateWithStatsClient, load_local_llm
from neuromesh.contracts import LLMClient, LLMRequest
from neuromesh.graphs import assign_roles, generate_graph
from neuromesh.tasks import get_task

FAKE_PIPELINE = '''
import json, re

class LocalLLM:
    def __init__(self, name):
        self.name = name

    def generate_with_stats(self, messages, max_new_tokens=None):
        prompt = messages[-1]["content"]
        if '"vote"' in prompt:
            text = json.dumps({"vote": 1})
        elif '"sum"' in prompt:
            pairs = re.findall(r"^(\\w+) network: \\w+ = (\\d+)", prompt, re.M)
            vals = {k: int(v) for k, v in pairs}
            text = json.dumps({"values": vals, "sum": sum(vals.values())})
        else:
            codes = dict(re.findall(r"^(F\\d): .* is (\\d+)\\.$", prompt, re.M))
            text = json.dumps({"facts": codes})
        return {"text": text, "prompt_tokens": 100, "completion_tokens": 20,
                "latency_seconds": 0.5}
'''


class Backend:
    def __init__(self, out=None, exc=None):
        self.out, self.exc = out, exc

    def generate_with_stats(self, messages, max_new_tokens=None):
        if self.exc:
            raise self.exc
        return self.out


def req(max_tokens=50):
    return LLMRequest(agent_id=0, messages=[{"role": "user", "content": "x"}],
                      max_tokens=max_tokens)


def test_adapter_maps_stats_and_satisfies_the_contract():
    client = GenerateWithStatsClient(Backend({"text": '{"vote": 0}', "prompt_tokens": 9,
                                              "completion_tokens": 3, "latency_seconds": 0.2}))
    assert isinstance(client, LLMClient)
    r = client.generate([req()])[0]
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.latency_s, r.error) == (
        '{"vote": 0}', 9, 3, 0.2, None)


def test_adapter_turns_exceptions_and_exhausted_budgets_into_errors():
    r = GenerateWithStatsClient(Backend(exc=RuntimeError("CUDA OOM"))).generate([req()])[0]
    assert r.error == "RuntimeError: CUDA OOM" and r.text == ""
    r = GenerateWithStatsClient(Backend({"text": "", "completion_tokens": 50})).generate(
        [req(50)])[0]
    assert "token budget" in r.error
    with pytest.raises(TypeError):
        GenerateWithStatsClient(object())


def test_load_local_llm_and_full_marks(tmp_path):
    (tmp_path / "model_pipeline.py").write_text(FAKE_PIPELINE)
    llm = load_local_llm("qwen8", tmp_path)
    for name in ("fact_propagation", "consensus", "aggregation"):
        g = assign_roles(generate_graph("er", 14, seed=0), seed=0)
        res = run_baseline(get_task(name).make_instance(g, 0), llm)
        assert res.scores["parse_ok"] == 1.0 and res.scores["llm_error"] == 0.0
    with pytest.raises(FileNotFoundError):
        load_local_llm("qwen8", tmp_path / "missing")


def test_cli_local_model_with_calibrated_aggregation(tmp_path, monkeypatch):
    hpc = tmp_path / "hpc"
    hpc.mkdir()
    (hpc / "model_pipeline.py").write_text(FAKE_PIPELINE)
    monkeypatch.syspath_prepend(str(hpc))
    out = tmp_path / "out"
    assert baseline_cli(["--local", "qwen8", "--hpc-dir", str(hpc), "--tasks", "aggregation",
                         "--seeds", "0", "1", "--agg-low", "100", "--agg-high", "999",
                         "--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "baseline.csv")))
    assert [r["value_range"] for r in rows] == ["100-999", "100-999"]
    assert all(r["model"] == "qwen8" and r["exact_accuracy"] == "1.0" for r in rows)
    answers = [json.loads(x) for x in (out / "baseline_answers.jsonl").read_text().splitlines()]
    assert all(100 <= v <= 999 for a in answers
               for v in json.loads(a["answer_text"])["values"].values())


def test_cli_requires_a_model_name_for_http(tmp_path):
    with pytest.raises(SystemExit):
        baseline_cli(["--base-url", "http://127.0.0.1:9", "--out", str(tmp_path)])
