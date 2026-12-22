import json
import urllib.error
import urllib.request

import pytest

from nadir import gcp, gui


def _post(url, action, args):
    base, token = url.split("/?t=")
    req = urllib.request.Request(f"{base}/api/{action}?t={token}", data=json.dumps(args).encode(), method="POST")
    return json.loads(urllib.request.urlopen(req).read())


def test_every_action_answers_with_its_cli_command(flight, tmp_path):
    folder, _ = flight
    server, app, url = gui.serve()
    try:
        r = _post(url, "inspect", {"photos": str(folder)})
        assert r["ok"] and r["result"]["photos"] == 6 and r["cli"] == f"nadir inspect {gui._q(folder)}"
        assert all(c["label"] and c["shown"] and c["needs"] for c in r["result"]["checks"])
        r = _post(url, "estimate", {"photos": str(folder)})
        assert r["ok"] and r["cli"].startswith("nadir estimate")
        r = _post(url, "status", {"out": str(tmp_path / "none")})
        assert not r["ok"] and r["error"]["error"] == "no_job" and r["error"]["fix"]
        with pytest.raises(urllib.error.HTTPError):  # every request needs the session token
            urllib.request.urlopen(url.split("?")[0])
        with pytest.raises(urllib.error.HTTPError):  # files outside the projects are not served
            urllib.request.urlopen(f"{url.split('/?')[0]}/file?path=/etc/hosts&t={app.token}")
    finally:
        server.shutdown()


def test_stage_text_reads_like_the_spec():
    job = {"state": "running", "stage": "sfm", "progress": 0.62, "eta_s": 130, "elapsed_s": 200,
           "stages": dict.fromkeys(["ingest", "features", "matching", "sfm", "bundle", "dense", "dem", "ortho"])}
    assert gui._stage_text(job) == "Stage 4/8 — sfm — 62% — about 2 min left"


def test_marks_become_an_odm_gcp_file(tmp_path):
    pts = [{"name": "A", "xyz": [1, 2, 3], "check": False, "obs": [["a.jpg", 10, 20], ["b.jpg", 11.5, 21]]},
           {"name": "B", "xyz": [4, 5, 6], "check": True, "obs": [["a.jpg", 30, 40]]}]
    assert gui.write_gcp_file(tmp_path / "g.txt", "EPSG:32617", pts) == 3
    crs, parsed = gcp.parse(tmp_path / "g.txt")
    assert crs.to_epsg() == 32617 and [p["check"] for p in parsed] == [False, True]
    assert parsed[0]["obs"] == [("a.jpg", 10.0, 20.0), ("b.jpg", 11.5, 21.0)]


def test_page_keeps_the_computer_use_contract():
    """AGENT_INTERFACE.md §4: every control has a unique label and every bound action/shortcut exists."""
    import re
    html = gui.PAGE.read_text()
    labels = re.findall(r'<(?:button|input|textarea)[^>]*aria-label="([^"]+)"', html)
    assert len(labels) >= 30 and len(labels) == len(set(labels))
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    bound = re.findall(r'(\w+): (?:\(\) =>|inspect|estimate|run|report|openReport|products|addPoint|locate|saveMarks|applyGcp)',
                       html.split("const bind = {")[1].split("};")[0])
    shortcuts = re.findall(r'Key\w: "(\w+)"', html)
    assert bound and shortcuts and set(bound + shortcuts) <= ids
    buttons = set(re.findall(r'<button id="(btn\w+|pick\w+)"', html))
    assert buttons <= set(shortcuts)  # every action has its key
    assert 'role="status"' in html and 'id="cli"' in html
