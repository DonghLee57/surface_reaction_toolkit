"""Verdicts and the report a result carries; provenance and history-keeping
files."""

import json
import logging

from srxnkit.evidence import files, provenance
from srxnkit.evidence.verdicts import GuardReport, Severity, Verdict


def _v(severity, kelvin=None, **kw):
    return Verdict("check.x", severity, "a check", 1.0, "< 2", kelvin=kelvin, **kw)


def test_a_failing_verdict_makes_the_report_untrusted_and_nothing_is_lost():
    report = GuardReport("run").add(_v(Severity.PASS)).add(_v(Severity.WARN))
    assert report.trusted and report.exit_code() == 0
    report.add(_v(Severity.FAIL)).add(None)
    assert not report.trusted and report.worst is Severity.FAIL
    assert len(report.verdicts) == 3 and report.exit_code() == 1


def test_the_report_ranks_by_severity_then_kelvin():
    report = GuardReport("run").extend([_v(Severity.WARN, 1.0), _v(Severity.LAW),
                                        _v(Severity.WARN, 5.0)])
    ranked = report.by_severity()
    assert [v.severity for v in ranked] == [Severity.LAW, Severity.WARN, Severity.WARN]
    assert ranked[1].kelvin == 5.0


def test_a_verdict_round_trips_through_its_dict_and_absorb_keeps_severity():
    v = _v(Severity.FAIL, interpretation="why", blind_to="what", defect_class="K1")
    assert Verdict.from_dict(v.to_dict()) == v
    child = GuardReport("child").add(v).to_dict()
    parent = GuardReport("parent").absorb({"guards": child}, "relax")
    assert not parent.trusted and parent.verdicts[0].detail.startswith("[relax]")
    assert GuardReport("p").absorb("not an artifact").verdicts == []


def test_format_names_what_the_check_is_blind_to():
    text = _v(Severity.WARN, blind_to="a lower saddle", defect_class="K1").format()
    assert "a lower saddle" in text and "defect class K1" in text


def test_a_law_violation_is_logged_at_critical(caplog):
    with caplog.at_level(logging.DEBUG, logger="srxnkit.evidence"):
        GuardReport("run").add(_v(Severity.LAW, interpretation="impossible"))
    assert any(r.levelno == logging.CRITICAL and "impossible" in r.getMessage()
               for r in caplog.records)


def test_the_report_writes_json(tmp_path):
    path = GuardReport("run").add(_v(Severity.INFO)).write(tmp_path / "g.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["trusted"] and data["n_checks"] == 1 and "utc" in data


def test_a_record_written_again_keeps_its_previous_revision(tmp_path):
    path = tmp_path / "out.json"
    files.write_json_preserving(path, {"a": 1})
    files.write_json_preserving(path, {"a": 1})          # same content: no revision
    assert not (tmp_path / ".history").exists()
    files.write_json_preserving(path, {"a": 2})
    revisions = list((tmp_path / ".history").iterdir())
    assert len(revisions) == 1 and json.loads(revisions[0].read_text()) == {"a": 1}
    assert json.loads(path.read_text()) == {"a": 2}


def test_a_file_stem_has_nothing_a_file_system_refuses():
    assert files.file_stem("Si*#1 a/b:c") == "Si_#1_a_b_c"


def test_provenance_records_only_what_it_was_given_and_the_packages_loaded():
    out = provenance.record({"fmax": 0.05}, runtime={"backend": "test"},
                            extra={"calculator": "EMT"})
    assert out["args"] == {"fmax": 0.05} and out["calculator"] == "EMT"
    env = out["environment"]
    assert env["backend"] == "test" and "numpy" in env and "srxnkit" in env
    assert "json" not in env                      # the standard library is not listed
    assert provenance.check_unread({"a": 1, "b": 2}, {"a"}) == ["b"]
    assert provenance.calculator_record(None) == {}
