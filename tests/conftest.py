import sys
from pathlib import Path
import pytest, yaml
sys.path.insert(0, str(Path(__file__).parents[1]))


@pytest.fixture(scope="session")
def data():
    from kenyaamlsim.sim import simulate
    return simulate(yaml.safe_load(open(Path(__file__).parents[1] / "configs/tiny.yaml")))
