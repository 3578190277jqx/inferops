from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Literal


Stage = Literal["log_analysis", "retrieval", "model_selection", "sqlite_write"]
STAGE_DURATION_METRIC = "inferops_log_evidence_stage_duration_seconds"


class StageTimings:
    def __init__(self) -> None:
        self.seconds: dict[Stage, float] = {}

    @contextmanager
    def measure(self, stage: Stage) -> Iterator[None]:
        started = perf_counter()
        try:
            yield
        finally:
            self.seconds[stage] = self.seconds.get(stage, 0.0) + (perf_counter() - started)

    def call[T](self, stage: Stage, operation: Callable[..., T], *args) -> T:
        with self.measure(stage):
            return operation(*args)
