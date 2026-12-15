"""Worker-side record, progress, frame, and stop channels."""

from contextlib import suppress
import io
from multiprocessing.connection import Connection
import pickle
from queue import Full, Queue
import socket
from threading import Thread

from ...core.errors import ControlAbort
from ...recording.worker import WorkerRecorder


class Telemetry:
    def __init__(self, telemetry_fd, frames_fd):
        self.channel = socket.socket(fileno=telemetry_fd) if telemetry_fd is not None else None
        if self.channel is not None:
            self.channel.setblocking(False)
        self.queue = Queue(maxsize=6) if frames_fd is not None else None
        self.writer = None
        if self.queue is not None:
            self.writer = Thread(target=self._write_frames, args=(frames_fd,), daemon=True)
            self.writer.start()
        self.recorder = None
        self.live = False
        self.request_id = None
        self.aborted = False
        self.reset_clock()

    def reset_clock(self):
        self.clock = {}
        self.last_progress = float("-inf")

    def configure(self, settings, live, features):
        self.recorder = WorkerRecorder(settings)
        self.live = live
        if guard := features.optional.get("set_tick_guard"):
            guard(self.guard)
        if record := features.optional.get("set_recorder"):
            record(self.capture)

    def guard(self):
        if self.channel is not None:
            with suppress(BlockingIOError):
                self.aborted |= self.channel.recv(16) == b"stop"
        if self.aborted:
            raise ControlAbort("operator_stop")

    def capture(self, sim_step, sim_time_s, robot, objects, cameras, *, interventions=()):
        self.clock = {"sim_step": sim_step, "sim_time_s": sim_time_s}
        frames = self.recorder.capture(
            sim_step=sim_step,
            sim_time_s=sim_time_s,
            robot=robot,
            objects=objects,
            cameras=cameras,
            request_id=self.request_id,
            interventions=interventions,
        )
        if self.channel is None or sim_time_s - self.last_progress < 0.1 - 1e-8:
            return
        self.last_progress = sim_time_s
        clock = {**self.clock, "request_id": self.request_id}
        with suppress(OSError):
            self.channel.send(pickle.dumps(clock))
        if self.live:
            self._preview(clock, frames or (cameras() if callable(cameras) else cameras))

    def _preview(self, clock, frames):
        from PIL import Image

        for camera, view in frames.items():
            rgb = view["rgb"] if isinstance(view, dict) else view
            image = Image.fromarray(rgb)
            image.thumbnail((480, 360))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=68)
            if self.queue is not None:
                with suppress(Full):
                    self.queue.put_nowait({**clock, "camera": camera, "jpeg": buffer.getvalue()})

    def _write_frames(self, fd):
        with Connection(fd) as outbound, suppress(OSError, EOFError):
            while (frame := self.queue.get()) is not None:
                outbound.send(frame)

    def close(self):
        try:
            if self.recorder is not None:
                self.recorder.close()
        finally:
            if self.channel is not None:
                self.channel.close()
            if self.writer is not None:
                with suppress(Full):
                    self.queue.put_nowait(None)
                self.writer.join(timeout=0.5)
