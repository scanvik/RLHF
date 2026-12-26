import threading
import time

from fastapi.testclient import TestClient

from apps import ModelServingManager, create_app
from orchestration import ContinualLearningOrchestrator
from tests.test_live_learning_api import FakeKnowledge


class SlowWorker:
    def __init__(self):
        self.finish = threading.Event()

    def train_evaluate_and_package(self, baseline_model=None):
        self.finish.wait(5)
        return {"status": "APPROVED", "ollama_model": "trained-before-rollback"}


def _run_job(rollback):
    worker = SlowWorker()
    manager = ModelServingManager("base", anchor_model="base")
    client = TestClient(
        create_app(
            ContinualLearningOrchestrator(active_model="base"),
            manager,
            live_knowledge=FakeKnowledge(web_count=1),
            training_worker=worker,
        )
    )
    job_id = client.post("/trigger_learning", json={"force": True}).json()["job_id"]
    if rollback:
        assert client.post("/models/rollback").status_code == 200
    worker.finish.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = client.get(f"/learning/jobs/{job_id}").json()
        if job["status"] not in {"QUEUED", "RUNNING"}:
            break
        time.sleep(0.01)
    return job, manager.get_active_model()


def test_job_does_not_promote_after_rollback():
    job, active_model = _run_job(rollback=True)
    assert job["status"] == "FAILED"
    assert "rolled back" in job["error"]
    assert active_model == "base"


def test_job_still_promotes_without_rollback():
    job, active_model = _run_job(rollback=False)
    assert job["status"] == "PROMOTED"
    assert active_model == "trained-before-rollback"
