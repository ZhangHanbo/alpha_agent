"""Read recorded evidence offline or explicitly re-run trusted simulator calls."""

from importlib import import_module
from os import PathLike
from pathlib import Path

from .contracts import ContractError, EpisodeBundle, MissingDependencyError, ReplayResult, ValidationReport

_Path = str | PathLike[str]
__all__ = ["inspect", "validate", "replay", "resimulate"]


def _runtime(name: str = "recording"):
    try:
        return import_module(f"alpha_agent.rigo.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != "alpha_agent":
            raise
        raise MissingDependencyError("Install alpha-agent-sdk[host] to review Rigo recordings") from exc


def inspect(path: _Path) -> EpisodeBundle:
    """Summarize surviving metadata and missing artifacts, including incomplete runs."""
    return EpisodeBundle.from_dict(_runtime().inspect_bundle(Path(path)))


def validate(path: _Path) -> ValidationReport:
    """Check integrity, event ordering and video alignment without opening a simulator."""
    return ValidationReport.from_dict(_runtime().validate_bundle(Path(path)))


def _destination(source: Path, output: _Path) -> Path:
    destination = Path(output)
    if destination.resolve().is_relative_to(source.resolve()):
        raise ContractError("Keep the replay output outside the source episode")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    return destination


def replay(path: _Path, *, output: _Path) -> ReplayResult:
    """Render the stored public timeline as HTML. No recorded tool is executed."""
    source = Path(path)
    destination = _destination(source, output)
    target = _runtime().export_html(source, output=destination)
    return ReplayResult(
        mode="replay",
        output=str(target),
        deterministic=None,
        original_calls=None,
        replay_calls=None,
        first_different_turn=None,
    )


def resimulate(path: _Path, *, output: _Path, record: str = "full") -> ReplayResult:
    """Execute stored calls via Rigo using a trusted simulator configuration.

    Checksums detect corruption. They do not authenticate executable paths in a
    bundle. Review the recorded configuration before resimulating external data.
    """
    source = Path(path)
    destination = _destination(source, output)
    if record not in _runtime().RECORDING_LEVELS:
        raise ContractError("Unrecognized recording level")
    report = validate(source)
    if not report.valid or not report.complete:
        raise ContractError("Resimulation requires a complete, valid episode bundle")
    runtime = _runtime("app.bundles")
    manifest = runtime.read_json(source / "manifest.json")
    config = manifest["provenance"].get("resolved_config", {})
    simulator = config.get("simulator", {})
    if config.get("backend") not in {"alphagym", "libero", "robocasa", "behavior"} or str(
        simulator.get("env_id", "")
    ).startswith("real."):
        raise ContractError("Only a supported simulator backend can be resimulated")
    return ReplayResult(mode="resimulate", **runtime.resimulate(source, record=record, output=destination))
