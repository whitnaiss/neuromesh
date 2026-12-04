"""The study page (``neuromesh dashboard``): one self-contained HTML file that explains the
experiment with a real run and shows every result, drawn with SVG by the page itself."""

from __future__ import annotations

__all__ = ["write_dashboard"]


def write_dashboard(*args, **kwargs):
    from neuromesh.viz.dashboard import write_dashboard as _write

    return _write(*args, **kwargs)
