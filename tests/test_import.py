import tomllib

import xlerobot_playground
from xlerobot_playground.onnx_policy_contract import catch_contract
from xlerobot_playground.tasks import PLANNED, list_envs


def test_registry_and_plan():
    assert xlerobot_playground.__version__
    assert list_envs() == ["XLeRobot-Juggle"]
    assert set(PLANNED) == {"XLeRobot-Catch", "XLeRobot-Juggle", "XLeRobot-Pass"}


def test_planned_modules_import_with_their_stage():
    import importlib

    stages = [importlib.import_module(m).STAGE for m in PLANNED.values()]
    assert stages == [3, 4, 5]


def test_catch_contract_uses_xlerobot_rl_schema():
    d = tomllib.loads(catch_contract().to_toml())
    assert set(d) == {"schema", "name", "rate_hz", "action_history", "trained_delay_frames", "inputs", "outputs"}
    assert catch_contract().observation_size() == 22
