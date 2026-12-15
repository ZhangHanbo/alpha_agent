"""Run-level JSONL metrics and optional TensorBoard scalars."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic


class RunMetrics:
    def __init__(self, directory, stage, *, resume):
        self.directory = Path(directory)
        self.stage = stage
        self.resume = resume
        self.started = monotonic()
        self.stream = None
        self.writer = None

    def __enter__(self):
        self.stream = (self.directory / "metrics.jsonl").open("x", encoding="utf-8", buffering=1)
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            pass
        else:
            self.writer = SummaryWriter(str(self.directory / "tensorboard"))
        self.record("started", resume=str(self.resume) if self.resume else None)
        return self

    def record(self, event, *, step=None, position=None, **values):
        row = {
            "version": 1,
            "stage": self.stage,
            "event": event,
            "step": step,
            "position": position,
            "wall_s": monotonic() - self.started,
            **values,
        }
        self.stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
        if self.writer is not None and event in {"group", "optimizer"}:
            axis = position if event == "group" else step
            for name, value in values.items():
                if type(value) in {int, float}:
                    self.writer.add_scalar(f"{self.stage}/{event}/{name}", value, axis)

    def finish(self, result):
        self.record("finished", **result)

    def __exit__(self, kind, error, _traceback):
        try:
            if error is not None:
                result = {"status": "failed", "error": str(error), "error_type": kind.__name__}
                self.finish(result)
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False) as pending:
                    json.dump(result, pending, sort_keys=True, allow_nan=False)
                    pending.write("\n")
                Path(pending.name).replace(self.directory / "summary.json")
        finally:
            self.stream.close()
            if self.writer is not None:
                self.writer.close()
