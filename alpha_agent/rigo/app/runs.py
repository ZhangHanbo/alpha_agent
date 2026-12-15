"""Track the durable evidence shared by recorded evaluation runs."""

from contextlib import contextmanager

from ..contracts import CONTRACT_VERSION
from ..core.jsonio import write_new_json
from ..eval import fault_schedule_digest
from ..recording import finish_run, start_run
from ..runtime.tools.profiles import fingerprint
from .evaluation import freeze_evaluation


_PORTABLE_EXCLUDED_PATHS = {"runtime_python", "source_root", "config_root", "rpent_root"}


def dependency_sources(config):
    roots = {config["backend"]: config.get("simulator", {}).get("source_root")}
    profile = config.get("tools", {})
    if isinstance(profile, dict):
        roots.update({name: settings.get("source_root") for name, settings in profile.get("providers", {}).items()})
    return roots


def build_manifest(config, cases, identity, profiles, client):
    portables = {
        "contract": CONTRACT_VERSION,
        "backend": config["backend"],
        "runtime_identity": identity,
        "simulator": {
            key: value for key, value in config.get("simulator", {}).items() if key not in _PORTABLE_EXCLUDED_PATHS
        },
        "profiles": profiles,
        "ordered_cases": cases,
        "runtime": config.get("runtime", {}),
        "tool_configuration": config.get("tools", {}),
        "fault_schedules": {case["id"]: fault_schedule_digest(case) for case in cases},
    }
    return {
        **portables,
        "comparison_sha256": fingerprint(portables),
        "client": client,
        "provenance": {"simulator": config.get("simulator", {}), "policy": config.get("policy", {})},
    }


class RecordedRun:
    """Freeze a case population and record the run around its execution."""

    def __init__(self, output, config, cases, *, client, partition, qualification=False, policy_identity=None):
        output.mkdir(parents=True)
        freeze_evaluation(
            output,
            config,
            cases,
            partition=partition,
            client=client,
            qualification=qualification,
            policy_identity=policy_identity,
        )
        self.output = output
        self.config = config
        self.cases = cases
        self.client = client
        self.protocol_path = output / "protocol.json"

    @contextmanager
    def record(self, *, argv=(), client_details=None):
        """Close the run record even when its workflow raises."""
        run = start_run(
            self.output, self.config, argv=argv, dependencies=dependency_sources(self.config), client=self.client
        )
        try:
            yield
        finally:
            details = client_details() if client_details is not None else None
            finish_run(self.output, run, client=details)

    def episode_path(self, index):
        return self.output / "episodes" / f"{index:05d}"

    def write_protocol(self, identity, profiles):
        manifest = build_manifest(self.config, self.cases, identity, profiles, self.client)
        write_new_json(self.protocol_path, manifest)
