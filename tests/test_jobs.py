import threading

import pytest

from transitlens.service import jobs


def wait(job, status, timeout=5.0):
    done = threading.Event()
    for _ in range(int(timeout / 0.01)):
        if job.status in status:
            return
        done.wait(0.01)
    raise AssertionError(f"job stayed {job.status}")


def test_a_job_runs_and_keeps_its_report_and_figure(tmp_path):
    figure = tmp_path / "f.png"
    manager = jobs.JobManager(lambda tic: ({"tic": tic}, figure))
    job = manager.submit(1133072)
    wait(job, (jobs.DONE,))
    assert job.report == {"tic": 1133072} and job.figure == figure and job.error is None
    assert manager.get(job.id) is job
    assert job.to_dict()["has_figure"] is True and "report" in job.to_dict()
    assert "report" not in job.to_dict(with_report=False)
    manager.shutdown()


def test_a_failure_is_reported_briefly_without_a_traceback():
    def run(tic):
        raise RuntimeError("no SPOC data for this star\nTraceback (most recent call last): ...")

    manager = jobs.JobManager(run)
    job = manager.submit(5)
    wait(job, (jobs.FAILED,))
    assert job.status == jobs.FAILED and job.report is None
    assert job.error == "The analysis failed (RuntimeError: no SPOC data for this star)."
    assert "Traceback" not in job.error
    manager.shutdown()


def test_asking_again_for_a_running_star_returns_the_same_job():
    gate = threading.Event()
    manager = jobs.JobManager(lambda tic: (gate.wait(5), ({}, None))[1], max_workers=1)
    first = manager.submit(7)
    assert manager.submit("7") is first
    assert manager.pending() == 1
    gate.set()
    wait(first, (jobs.DONE,))
    assert manager.submit(7) is not first  # a finished star is analysed afresh
    manager.shutdown()


def test_too_many_waiting_jobs_are_refused():
    gate = threading.Event()
    manager = jobs.JobManager(lambda tic: (gate.wait(5), ({}, None))[1], max_workers=1,
                              max_pending=2)
    manager.submit(1)
    manager.submit(2)
    with pytest.raises(jobs.QueueFull):
        manager.submit(3)
    gate.set()
    manager.shutdown()


def test_old_finished_jobs_are_forgotten_but_unfinished_ones_are_kept():
    manager = jobs.JobManager(lambda tic: ({}, None), keep=3)
    seen = []
    for tic in range(1, 8):
        job = manager.submit(tic)
        wait(job, (jobs.DONE,))
        seen.append(job)
    assert manager.get(seen[-1].id) is seen[-1]
    assert manager.get(seen[0].id) is None
    manager.shutdown()


@pytest.mark.parametrize("value, expected", [
    (1133072, 1133072), ("1133072", 1133072), (" 42 ", 42), (3.0, 3),
    (9_999_999_999, 9_999_999_999)])
def test_valid_tic_ids(value, expected):
    assert jobs.validate_tic_id(value) == expected


@pytest.mark.parametrize("value", [0, -5, 10_000_000_000, "abc", "", "12.5", 2.5, True, None,
                                   "1; DROP TABLE", "../../etc/passwd"])
def test_invalid_tic_ids_are_refused(value):
    with pytest.raises(ValueError):
        jobs.validate_tic_id(value)


def test_a_runner_that_reports_progress_sets_the_stage_while_running():
    gate, started = threading.Event(), threading.Event()

    def run(tic, progress=None):
        progress("download")
        started.set()
        gate.wait(5)
        progress("search")
        return {}, None

    manager = jobs.JobManager(run)
    job = manager.submit(9)
    assert started.wait(5)
    assert job.to_dict(with_report=False)["stage"] == "download"
    gate.set()
    wait(job, (jobs.DONE,))
    assert job.stage is None
    manager.shutdown()
