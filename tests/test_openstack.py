"""OpenStack milestone 2 checks: parser, masking, label isolation, early warning timing, agent tools."""
import inspect

import pandas as pd
import pytest

from logpulse.openstack import pipeline as op

CFG = op.load_config()
LINE = ('nova-api.log.2017-05-14_21:27:04 2017-05-14 19:39:01.445 25746 INFO nova.osapi_compute.wsgi.server [req-5a2050e7-b381-4ae9-92d2-8b08e9f9f4c0 '
        '113d 54fa - - -] 10.11.10.1 "GET /v2/54fa/servers/detail HTTP/1.1" status: 200 len: 1583 time: 0.1919448')


def test_parser_and_api_fields():
    m = op.LINE.match(LINE)
    assert m and m["level"] == "INFO" and m["src"].startswith("nova-api")
    a = op.API.search(m["content"])
    assert a["status"] == "200" and float(a["time"]) == pytest.approx(0.1919448)
    assert op.LINE.match("nova-compute.log.1 2017-05-16 03:19:45.356 2931 ERROR oslo_service.periodic_task")   # content-less traceback line


def test_masking_removes_ids():
    s = op.masker(CFG)("[instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] Took 41.81 seconds to spawn on 10.11.10.1")
    assert "<UUID>" in s and "<IP>" in s and "41.81" not in s


def test_detection_never_reads_labels():
    for fn in (op.parse, op.templates, op.sessions, op.fit_detect, op.early_warning, op.windows):
        assert "labels" not in inspect.getsource(fn) and "anomaly_labels" not in inspect.getsource(fn)


needs = pytest.mark.skipif(not (op.ROOT / CFG["paths"]["processed"] / "os_sessions.parquet").exists(), reason="run the OpenStack pipeline first")


@needs
def test_early_warning_fires_before_boot_completes():
    s = pd.read_parquet(op.ROOT / CFG["paths"]["processed"] / "os_sessions.parquet")
    w = s[s.ew_warned & s.t_spawned.notna()]
    assert len(w) and (w.ew_warn_ts < w.t_spawned).all()


@needs
def test_agent_tools_and_trace():
    from logpulse.openstack.agent import OpenStackLogAgent, get_evidence
    assert not get_evidence(["1; DROP TABLE x"])["ok"]
    r = OpenStackLogAgent().analyse("test", limit=3)
    assert r.trace and all(s.ok for s in r.trace) and all(f["evidence"] for f in r.findings)
