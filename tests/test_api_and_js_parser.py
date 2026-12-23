"""Tests for Phase 6 FastAPI endpoints and Python-vs-JavaScript formula parser parity."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.data.formula_parser import parse_formula

ROOT = Path(__file__).resolve().parents[1]

SHARED_VALID_FORMULAS = [
    "Fe2O3",
    "Ag(AuS)2",
    "Ag(W3Br7)2",
    "K3[Fe(CN)6]",
    "[NH4]2SO4",
    "Na2[Fe(CN)5(NO)]",
    "Ag0.5Ge1Pb1.75S4",
    "Ba0.05Sr0.95TiO3",
    "  H2 O  ",
    "CuInSe2",
    "Cu2ZnSnS4",
    "Fe0.70Cr0.12Ni0.10Co0.05Mo0.02C0.01",
    "Si",
]

SHARED_INVALID_FORMULAS = [
    "",
    "   ",
    "Xx2O3",
    "Fe(O2",
    "Fe(O2]",
    "Fe2O)3",
    "Fe()O",
    "Fe2O-1",
    "Fe0O3",
    "Fe0.00O3",
    "12345",
    "2H2O",
    "Fe..2O",
    "Zz2O3",
]


def test_python_and_javascript_parser_parity() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required to execute JS parser parity tests"

    valid_payload = []
    for f in SHARED_VALID_FORMULAS:
        parsed = parse_formula(f)
        valid_payload.append(
            {
                "formula": f,
                "elements": list(parsed.elements),
                "fractions": [float(x) for x in parsed.fractions],
                "atomic_numbers": list(parsed.atomic_numbers),
            }
        )

    for bad in SHARED_INVALID_FORMULAS:
        with pytest.raises(ValueError):
            parse_formula(bad)

    payload = json.dumps({"valid": valid_payload, "invalid": SHARED_INVALID_FORMULAS})
    proc = subprocess.run(
        [node_bin, str(ROOT / "tests" / "test_parser_parity.mjs"), payload],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["valid_checked"] == len(SHARED_VALID_FORMULAS)
    assert out["invalid_checked"] == len(SHARED_INVALID_FORMULAS)


def test_fastapi_health_predict_and_static_ui() -> None:
    with TestClient(app) as client:
        # 1. Health endpoint
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert set(h_json["tasks"]) == {"matbench_steels", "matbench_expt_gap"}
        assert h_json["validation_status"] == "computational, not experimentally validated"

        # 2. Steels prediction + custom weights effect
        p1 = client.post(
            "/predict",
            json={
                "formula": "Fe0.70Cr0.12Ni0.10Co0.05Mo0.02C0.01",
                "task": "matbench_steels",
                "weights": {"hhi_reserve": 0.4, "scarcity": 0.3, "toxicity": 0.3},
            },
        )
        assert p1.status_code == 200
        d1 = p1.json()
        assert d1["units"] == "MPa"
        assert d1["aleatoric_std"] > 0.0
        assert d1["epistemic_std"] > 0.0
        assert 0.0 <= d1["sustainability_score"] <= 1.0
        assert d1["validation_status"] == "computational, not experimentally validated"
        assert sum(e["fraction"] for e in d1["elements"]) == pytest.approx(1.0, abs=1e-4)

        p2 = client.post(
            "/predict",
            json={
                "formula": "Fe0.70Cr0.12Ni0.10Co0.05Mo0.02C0.01",
                "task": "matbench_steels",
                "weights": {"hhi_reserve": 1.0, "scarcity": 0.0, "toxicity": 0.0},
            },
        )
        assert p2.status_code == 200
        assert p2.json()["sustainability_score"] != pytest.approx(d1["sustainability_score"], abs=1e-4)

        # 3. Band gap prediction: non-negative clipping + SMACT neutrality check
        g_metal = client.post("/predict", json={"formula": "Fe", "task": "matbench_expt_gap"})
        assert g_metal.status_code == 200
        gm = g_metal.json()
        assert gm["units"] == "eV"
        assert gm["y_pred"] >= 0.0
        assert gm["charge_neutral"] is True

        g_sc = client.post("/predict", json={"formula": "CuInSe2", "task": "matbench_expt_gap"})
        assert g_sc.status_code == 200
        assert g_sc.json()["charge_neutral"] is True

        # 4. Invalid formula rejected cleanly
        bad = client.post("/predict", json={"formula": "Xx2O3", "task": "matbench_expt_gap"})
        assert bad.status_code == 422

        # 5. Static frontend & data assets served cleanly
        home = client.get("/")
        assert home.status_code == 200
        assert "EvKAN-Attn" in home.text

        for asset in [
            "/styles.css",
            "/js/parser.js",
            "/js/app.js",
            "/js/charts.js",
            "/data/pareto_steels.json",
            "/data/pareto_gap.json",
            "/data/elements.json",
            "/data/splines_steels.json",
            "/data/splines_gap.json",
        ]:
            resp = client.get(asset)
            assert resp.status_code == 200, f"Expected 200 for {asset}"


def test_web_html_dom_ids_and_offline_guardrails() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    app_js = (ROOT / "web" / "js" / "app.js").read_text(encoding="utf-8")

    # Every el("...") referenced in app.js must exist as id="..." in index.html
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'\bel\("([^"]+)"\)', app_js))
    missing = js_ids - html_ids
    assert not missing, f"Missing DOM IDs in index.html: {missing}"

    # Verify zero third-party UI/chart CDN frameworks
    lower_html = html.lower()
    for banned in ["react", "vue", "bootstrap", "tailwind", "chart.js", "plotly", "d3."]:
        assert banned not in lower_html

    # Verify semantic accessibility essentials
    assert 'role="tablist"' in html
    assert 'class="skip-link"' in html
    assert "computational, not experimentally validated" in lower_html

