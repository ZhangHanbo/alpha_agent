"""Load the earlier nested learner APIs without separate packages on disk."""

from importlib import import_module
from importlib.abc import Loader
from importlib.util import spec_from_loader

from ..core.compat import moved


_PREFIX = "alpha_agent.rigo.learn."
_DATASET = (
    _PREFIX + "dataset",
    (
        "DATASET_VERSION",
        "pack_observation",
        "unpack_observation",
        "read_demonstrations",
        "write_demonstration",
    ),
)
_DEMONSTRATIONS = (_PREFIX + "demonstrations", ("export_demonstration", "replay_success"))
_PREPARE = (_PREFIX + "prepare", ("ADMISSION_VERSION", "prepare_data", "write_replay_admission"))
_ROLLOUTS = ("alpha_agent.rigo.app.rollouts", ("ParallelRollouts",))
_POLICY_CHECKPOINT = "alpha_agent.rigo.drivers.vlm.checkpoint"
_METRICS = (_PREFIX + "metrics", ("RunMetrics",))
_SAMPLE_REPLAY = (_PREFIX + "sample_replay", ("verify_sample",))
_REPORT = (_PREFIX + "report", ("write_training_report",))
_TRAINER = (
    (_PREFIX + "dataset", ("write_demonstration",)),
    (_PREFIX + "grpo", ("group_advantages", "train_grpo")),
    _SAMPLE_REPLAY,
    (_PREFIX + "sft", ("train_sft",)),
)
_EAGER = {
    "data": (_DATASET, _DEMONSTRATIONS, _PREPARE),
    "evaluation": ((_POLICY_CHECKPOINT, ("with_checkpoint",)),),
    "logging": (_METRICS,),
    "logging.artifacts": (("alpha_agent.rigo.core.jsonio", ("write_json_artifact",)),),
    "training": _TRAINER,
    "training.trainer": _TRAINER,
    "visualization": (_REPORT,),
}
_LAZY = {
    "data.dataset": _DATASET,
    "data.demonstrations": _DEMONSTRATIONS,
    "data.preprocess": _PREPARE,
    "envs": _ROLLOUTS,
    "envs.rollouts": _ROLLOUTS,
    "evaluation.checkpoints": (_POLICY_CHECKPOINT, ("policy_provenance", "with_checkpoint")),
    "logging.metrics": _METRICS,
    "training.checkpoints": (_PREFIX + "checkpoints", ("save_checkpoint", "restore_checkpoint")),
    "training.sample_replay": _SAMPLE_REPLAY,
    "visualization.report": _REPORT,
}


class _LearnerAliasLoader(Loader):
    def exec_module(self, module):
        alias = module.__name__.removeprefix(_PREFIX)
        module.__doc__ = "Compatibility imports for an earlier Rigo learner API."
        if alias in _LAZY:
            target, symbols = _LAZY[alias]
            module.moved = moved
            module.__getattr__ = moved(module.__name__, target, symbols)
        else:
            symbols = []
            for target, names in _EAGER[alias]:
                source = import_module(target)
                for name in names:
                    setattr(module, name, getattr(source, name))
                symbols.extend(names)
        if "." not in alias:
            module.__all__ = sorted(symbols)


_LOADER = _LearnerAliasLoader()


def find_alias_spec(fullname):
    """Return a virtual legacy package or module spec for a known alias."""
    alias = fullname.removeprefix(_PREFIX)
    if alias != fullname and (alias in _EAGER or alias in _LAZY):
        return spec_from_loader(fullname, _LOADER, is_package="." not in alias)
    return None
