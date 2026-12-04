"""``neuromesh dashboard``: the whole study as one self-contained HTML page.

The page explains the experiment with a real 7-agent run played round by round, then shows the
five network shapes, every run, the results of each game, the robustness runs, the statistics
and the checks, all from the logged runs (``story.build_bundle``). It needs no plotting library
and no network connection: the charts are SVG drawn by the page's own script
(``assets/story.js``); only the Literata font is fetched from Google Fonts, with fallbacks.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
from importlib import resources
from pathlib import Path

from neuromesh.viz.story import build_bundle

#: In previews: show any script error on the page itself.
DEBUG_SCRIPT = ('<script>window.addEventListener("error",e=>{const d=document.createElement("div");'
                'd.className="err";d.textContent="Script error: "+e.message+" (line "+e.lineno+")";'
                'document.body.appendChild(d);});</script>')


def _asset(name: str) -> str:
    return resources.files("neuromesh.viz").joinpath("assets", name).read_text(encoding="utf-8")


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001 - not a checkout
        return "unknown"


def _clean(x):
    """NaN and infinity have no JSON form (a browser would refuse the whole data block)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def render(bundle: dict, debug: bool = False) -> str:
    """The page for a bundle: template + stylesheet + script + the data as strict JSON."""
    data = json.dumps(_clean(bundle), separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).replace("</", "<\\/")
    page = _asset("story.html")
    for key, value in (("{{CSS}}", _asset("story.css")), ("{{JS}}", _asset("story.js")),
                       ("{{DEBUG}}", DEBUG_SCRIPT if debug else "")):
        page = page.replace(key, value)
    return page.replace("{{DATA}}", data)


def write_dashboard(roots: list[Path], out: Path, *, check: list[Path] | None = None,
                    include_archived: bool = False, debug: bool = False) -> Path:
    """Build the page from the results under ``roots`` (and the GPU check runs under
    ``check``) and write it to ``out``."""
    bundle = build_bundle([Path(r) for r in roots],
                          check=[Path(c) for c in check] if check else None,
                          include_archived=include_archived)
    bundle["meta"]["built"] = dt.date.today().isoformat()
    bundle["meta"]["code"] = _git_sha()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(bundle, debug=debug), encoding="utf-8")
    return out
