import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fakes import FakeAdzuna, FakeLLM, make_client  # noqa: E402
from fixtures import synthetic  # noqa: E402

from scout import config, jobs, llm  # noqa: E402


@pytest.fixture
def fake_llm():
    fake = FakeLLM()
    llm.set_client(fake)
    yield fake
    llm.set_client(None)


@pytest.fixture
def adzuna(tmp_path):
    fake = FakeAdzuna({
        "data analyst": synthetic.data_analyst_bangalore(),
        "civil engineer": synthetic.civil_engineer_texas(),
        "engineer": synthetic.civil_engineer_texas(),      # generic title search ("all disciplines")
    })
    client = make_client(fake, tmp_path)
    jobs.set_adzuna(client)
    yield fake, client
    jobs.set_adzuna(None)


@pytest.fixture(autouse=True)
def _no_plan_approval(monkeypatch):
    monkeypatch.setattr(config, "SCOUT_PLAN_APPROVAL", False)
