"""Interactive study dashboard (``neuromesh dashboard``): Plotly charts, topology builds and
run replays in one HTML page. Needs the ``viz`` extra (``pip install -e ".[viz]"``)."""

from __future__ import annotations

__all__ = ["write_dashboard"]


def write_dashboard(*args, **kwargs):
    from neuromesh.viz.dashboard import write_dashboard as _write

    return _write(*args, **kwargs)
