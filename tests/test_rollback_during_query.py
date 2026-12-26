import asyncio
import threading
import time

import httpx
import pytest

from apps import ModelServingManager, create_app
from orchestration import ContinualLearningOrchestrator


class SlowModel:
    def __init__(self):
        self.started = threading.Event()

    def generate(self, prompt):
        self.started.set()
        time.sleep(0.5)
        return "answer"


@pytest.mark.parametrize("path", ["/models/rollback", "/models/promote"])
def test_model_swap_during_query_does_not_freeze_server(path):
    model = SlowModel()
    orchestrator = ContinualLearningOrchestrator(active_model=model, anchor_model="anchor")
    orchestrator.candidate_model = "candidate"
    app = create_app(orchestrator, ModelServingManager(model, anchor_model="anchor"))
    statuses = []

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            query = asyncio.create_task(client.post("/query", json={"query": "slow question"}))
            while not model.started.is_set():
                await asyncio.sleep(0.01)
            swap = await client.post(path, json={})
            statuses.extend([swap.status_code, (await query).status_code])

    # A daemon thread, so that a deadlock fails the test instead of hanging the suite.
    runner = threading.Thread(target=lambda: asyncio.run(scenario()), daemon=True)
    runner.start()
    runner.join(timeout=10)
    assert statuses == [200, 200]
