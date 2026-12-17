"""Static UI and CSS guards for per-worker model lifecycle controls."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "engines" / "zako" / "tools" / "zako_serving" / "web"


def test_workers_ui_and_css_table_alignment_guards() -> None:
    workers_js = (WEB / "admin" / "workers.js").read_text()
    css = (WEB / "admin_ui.css").read_text()

    assert "worker-model-pill" in workers_js
    assert "handleWorkerModelLifecycle" in workers_js
    assert "/admin/api/cluster/nodes/" in workers_js
    assert '"/models/"' in workers_js
    assert 'textContent: "Warm"' in workers_js
    assert 'textContent: "Unload"' in workers_js

    # Guard: never put display: flex on a <td> rule in our appended CSS
    tail_css = css.split("/* Per-worker model lifecycle pills", 1)[1]
    for match in re.finditer(r"([^{}]+)\{([^{}]+)\}", tail_css):
        selector, block = match.group(1), match.group(2)
        if re.search(r"\btd\b", selector):
            assert "display: flex" not in block and "display:flex" not in block
