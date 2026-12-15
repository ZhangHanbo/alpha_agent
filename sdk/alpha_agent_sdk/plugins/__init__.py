"""The worker API has no runtime, networking or simulator dependencies."""

from .adapter import Adapter, ModelAdapter
from .agent import DecisionPlugin
from .harness import Harness
from .proposal import Proposal, propose

CONTRACT = "rigo.plugin/v1"

__all__ = ["CONTRACT", "Adapter", "DecisionPlugin", "Harness", "ModelAdapter", "Proposal", "propose"]
