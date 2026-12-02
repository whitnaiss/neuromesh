"""``neuromesh check-env``: can this machine run experiments, and will they be comparable?

Checks, each reported PASS / FAIL / INFO:

1. Python >= 3.10 and the packages the runner needs (networkx, numpy, pydantic,
   pyyaml); pandas/scipy/matplotlib are only needed for ``neuromesh report``.
2. **Graph reproducibility:** every committed seed-0 fixture in
   ``data/fixtures/graphs`` is regenerated and compared edge by edge. A mismatch
   means this NetworkX/NumPy combination builds different graphs, so results
   from here are not comparable with results built elsewhere.
3. The results folder is writable and not on node-local temporary storage.
4. The model: weights present and CUDA visible (``hf_local``), Ollama reachable
   with the model pulled (``ollama``), or nothing needed (``mock``).

Nothing is installed or downloaded.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_checks(args) -> int:
    results: list[tuple[str, str, str]] = []

    def add(level: str, name: str, detail: str) -> None:
        results.append((level, name, detail))

    add("PASS" if sys.version_info >= (3, 10) else "FAIL", "python", sys.version.split()[0])
    for module, pip_name in (("networkx", "networkx"), ("numpy", "numpy"),
                             ("pydantic", "pydantic"), ("yaml", "pyyaml")):
        try:
            mod = importlib.import_module(module)
            add("PASS", module, getattr(mod, "__version__", "?"))
        except ImportError:
            add("FAIL", module, f"missing (pip package {pip_name})")
    for module in ("pandas", "scipy", "matplotlib"):
        try:
            mod = importlib.import_module(module)
            add("INFO", module, f"{getattr(mod, '__version__', '?')} (for `neuromesh report`)")
        except ImportError:
            add("INFO", module, "missing: only `neuromesh report` needs it")

    if not getattr(args, "skip_graphs", False):
        _check_graphs(add)
    _check_results_dir(add, Path(args.results_dir))
    if args.model:
        _check_model(add, args)

    for level, name, detail in results:
        print(f"[{level}] {name}: {detail}")
    failed = [r for r in results if r[0] == "FAIL"]
    print(f"check-env: {len(failed)} failure(s)")
    return 5 if failed else 0


def _check_graphs(add) -> None:
    try:
        from neuromesh.graphs import assign_roles, generate_graph, load_fixture_set
    except ImportError as exc:
        add("FAIL", "graphs", f"cannot import neuromesh.graphs: {exc}")
        return
    fixture_dir = REPO_ROOT / "data" / "fixtures" / "graphs"
    try:
        fixtures = load_fixture_set(fixture_dir)
    except FileNotFoundError as exc:
        add("INFO", "graph fixtures", f"not found ({exc})")
        return
    mismatched = []
    for (topology, n, seed), (fixture, _meta) in sorted(fixtures.items()):
        graph = assign_roles(generate_graph(topology, n, seed=seed), seed=seed)
        same = sorted(map(sorted, graph.edges())) == sorted(map(sorted, fixture.edges()))
        if not same:
            mismatched.append(f"{topology}/n{n}/s{seed}")
    if mismatched:
        add("FAIL", "graph reproducibility",
            f"{len(mismatched)}/{len(fixtures)} graphs differ from the committed fixtures "
            f"({', '.join(mismatched[:5])}...): this NetworkX/NumPy builds different graphs")
    else:
        add("PASS", "graph reproducibility",
            f"{len(fixtures)}/{len(fixtures)} regenerated graphs match the committed fixtures")


def _check_results_dir(add, results_dir: Path) -> None:
    from neuromesh.runner.storage import persistent_storage_warning

    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=results_dir, prefix=".write-test-"):
            pass
        add("PASS", "results dir", f"{results_dir.resolve()} is writable")
    except OSError as exc:
        add("FAIL", "results dir", f"{results_dir}: {exc}")
        return
    warning = persistent_storage_warning(results_dir)
    if warning:
        add("FAIL" if os.environ.get("SLURM_JOB_ID") else "INFO", "results storage", warning)


def _check_model(add, args) -> None:
    from neuromesh.llm.profiles import get_profile

    try:
        profile = get_profile(args.model)
    except KeyError as exc:
        add("FAIL", "model", str(exc))
        return
    add("INFO", "model profile", f"{profile.name}: {profile.backend} {profile.model_id}"
        + ("" if profile.validated else " (NOT validated; needs approval)"))
    if profile.backend == "hf_local":
        models_dir = Path(args.models_dir or os.environ.get("NEUROMESH_MODELS_DIR")
                          or REPO_ROOT / "hpc" / "models")
        config = models_dir / profile.name / "config.json"
        add("PASS" if config.is_file() else "FAIL", "model weights",
            f"{config}" + ("" if config.is_file() else " missing (never downloaded here: set "
                           "NEUROMESH_MODELS_DIR to the folder that holds the weights)"))
        if not os.environ.get("SLURM_JOB_ID"):
            # Importing torch on an Explorer login node gets the process killed (seen Dec 2).
            add("INFO", "cuda", "not checked outside a Slurm job (torch is too heavy for a "
                "login node); GPU jobs check it at start")
            return
        try:
            import torch
            import transformers

            cuda = torch.cuda.is_available()
            add("PASS" if cuda else "FAIL", "cuda",
                f"torch {torch.__version__}, transformers {transformers.__version__}, "
                + (torch.cuda.get_device_name(0) if cuda else "no GPU visible in this job"))
        except ImportError as exc:
            add("FAIL", "torch/transformers", str(exc))
    elif profile.backend == "ollama":
        from neuromesh.llm.base import LLMInfrastructureError
        from neuromesh.llm.ollama import OllamaClient

        try:
            info = OllamaClient(profile.model_id, args.ollama_host).describe()
            add("PASS", "ollama", f"{info['host']} v{info.get('ollama_version')} has "
                f"{profile.model_id} ({info['weights_id']})")
        except LLMInfrastructureError as exc:
            add("FAIL", "ollama", str(exc))
    else:
        add("PASS", "model", "mock backend needs nothing")


__all__ = ["run_checks"]
