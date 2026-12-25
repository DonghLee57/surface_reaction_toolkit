"""Verdicts and the report a result carries; provenance and history-keeping
files."""

import json
import logging
import os
import shutil
import subprocess
from typing import ClassVar

import pytest

from srxnkit.validation import provenance, records
from srxnkit.validation.verdicts import GuardReport, Severity, Verdict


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
    with caplog.at_level(logging.DEBUG, logger="srxnkit.validation"):
        GuardReport("run").add(_v(Severity.LAW, interpretation="impossible"))
    assert any(r.levelno == logging.CRITICAL and "impossible" in r.getMessage()
               for r in caplog.records)


def test_the_report_writes_json(tmp_path):
    path = GuardReport("run").add(_v(Severity.INFO)).write(tmp_path / "g.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["trusted"] and data["n_checks"] == 1 and "utc" in data


def test_a_record_written_again_keeps_its_previous_revision(tmp_path):
    path = tmp_path / "out.json"
    records.write_json_preserving(path, {"a": 1})
    records.write_json_preserving(path, {"a": 1})          # same content: no revision
    assert not (tmp_path / ".history").exists()
    records.write_json_preserving(path, {"a": 2})
    revisions = list((tmp_path / ".history").iterdir())
    assert len(revisions) == 1 and json.loads(revisions[0].read_text()) == {"a": 1}
    assert json.loads(path.read_text()) == {"a": 2}


def test_a_file_stem_has_nothing_a_file_system_refuses():
    assert records.file_stem("Si*#1 a/b:c") == "Si_#1_a_b_c"


def test_provenance_records_only_what_it_was_given_and_the_packages_loaded():
    out = provenance.record({"fmax": 0.05}, runtime={"backend": "test"},
                            extra={"calculator": "EMT"})
    assert out["args"] == {"fmax": 0.05} and out["calculator"] == "EMT"
    env = out["environment"]
    assert env["backend"] == "test" and "numpy" in env and "srxnkit" in env
    assert "json" not in env                      # the standard library is not listed
    assert provenance.check_unread({"a": 1, "b": 2}, {"a"}) == ["b"]
    assert provenance.calculator_record(None) == {}


def test_a_file_is_known_by_its_hash_and_a_missing_one_by_none(tmp_path):
    import hashlib
    path = tmp_path / "potential"
    path.write_bytes(b"parameters")
    assert provenance.sha256(path) == hashlib.sha256(b"parameters").hexdigest()
    assert provenance.sha256(tmp_path / "missing") is None


def test_a_folder_outside_a_repository_and_a_machine_without_git_say_so(tmp_path, monkeypatch):
    here = provenance.git_describe(tmp_path)
    assert here["commit"] is None
    here["commit"] = "changed by the caller"
    assert provenance.git_describe(tmp_path)["commit"] is None

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(provenance.subprocess, "run", missing)
    provenance._git_state.cache_clear()
    described = provenance.git_describe(tmp_path)
    assert described["commit"] is None and described["note"]
    provenance._git_state.cache_clear()


def test_a_calculator_is_described_by_its_plain_parameters():
    class Potential:
        parameters: ClassVar[dict] = {"cutoff": 5.0, "model": object()}
    record = provenance.calculator_record(Potential())
    assert record["calculator"] == "Potential" and record["parameters"] == {"cutoff": 5.0}
    assert provenance.calculator_record(None) == {}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_describing_a_repository_does_not_write_to_it(tmp_path):
    """A plain ``git status`` takes the index lock to store what it found;
    stopped at that moment, it leaves the repository locked."""
    def git(*args):
        subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.org", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init")
    (tmp_path / "file").write_text("text")
    git("add", "file")
    git("commit", "-m", "one file")
    os.utime(tmp_path / "file", (1e9, 1e9))            # same text, another time
    index = (tmp_path / ".git" / "index").read_bytes()
    described = provenance.git_describe(tmp_path)
    assert described["commit"] and described["dirty"] is False
    assert (tmp_path / ".git" / "index").read_bytes() == index


def test_a_verdict_prints_what_it_cannot_see_as_such():
    text = Verdict("a.b", Severity.PASS, "", blind_to="the solvent").format()
    assert "does not see: the solvent" in text and "NOT affected" not in text
