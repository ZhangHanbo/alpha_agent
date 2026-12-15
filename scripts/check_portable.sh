#!/usr/bin/env bash
# Python 3.11 with AlphaGym, cap-harness, HIVE and its wire dependencies on sys.path.
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python -B -c 'from alpha_gym.evaluation import cohorts; import cap_harness, hive.wire'
python -B -m pytest --strict-markers --fail-on-skip -p no:cacheprovider -q \
  tests/sdk/test_portable.py tests/integration/test_alpha_eval_benchmark.py \
  tests/integration/test_portable_hive.py tests/integration/test_hive_franka_wire.py "$@"

# Studio's isolated development job can run without Rigo. This integration job cannot.
if [[ -n "${CAP_STUDIO_ROOT:-}" ]]; then
  cd "$CAP_STUDIO_ROOT"
  export PYTHONPATH="$PWD:$PWD/src:${PYTHONPATH:-}"
  "${STUDIO_PYTHON:-python}" -B - <<'PY'
import pytest
import sys
from alpha_agent.rigo.interfaces.sdk import portable
from cap_harness.sim_replay.integration import portable as studio_portable

class RequireAll:
    def pytest_sessionfinish(self, session, exitstatus):
        reports = session.config.pluginmanager.get_plugin("terminalreporter").stats
        if reports.get("skipped") or not reports.get("passed"):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "tests/sim_replay/test_portable.py",
                      "tests/sim_replay/test_v3_sdk.py", "tests/sim_replay/test_tasks_v3.py"],
                     plugins=[RequireAll()]))
PY
fi
