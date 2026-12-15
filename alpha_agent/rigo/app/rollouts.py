"""Bind the application episode factory to the parallel rollout collector."""

from ..learn.rollouts import ParallelRollouts as RolloutCollector
from .episodes import hosted_episode


class ParallelRollouts(RolloutCollector):
    """Preserve the hosted default offered by the original rollout entry point."""

    def __init__(self, config, *, workers=1, resume_root=None, expected_identity=None, host=None):
        super().__init__(
            config,
            workers=workers,
            resume_root=resume_root,
            expected_identity=expected_identity,
            host=hosted_episode if host is None else host,
        )
