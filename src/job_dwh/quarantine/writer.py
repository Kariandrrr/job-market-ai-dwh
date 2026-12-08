import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal


class QuarantineThresholdExceeded(RuntimeError):
    """Raised when the share of invalid records breaches the circuit-breaker limit."""

@dataclass(slots=True)
class QuarantineRecord:
    """Dead-letter record capturing a failed contract check and its original payload."""

    stage: Literal["ingestion", "llm"]
    logical_date: str
    record_source: str
    source_vacancy_id: str | None
    error_reason: str
    raw_payload: str
    failed_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "stage": self.stage,
                "logical_date": self.logical_date,
                "record_source": self.record_source,
                "source_vacancy_id": self.source_vacancy_id,
                "error_reason": self.error_reason,
                "raw_payload": self.raw_payload,
                "failed_at": self.failed_at,
            },
            ensure_ascii=False,
        )

class QuarantineBuffer:
    """Collects rejected records during a batch run and enforces quality thresholds."""

    def __init__(self,
                 stage: Literal["ingestion", "llm"],
                 logical_date: str,
                 warn_rate: float = 0.05,
                 fail_rate: float = 0.30) -> None:
        self.stage = stage
        self.logical_date = logical_date
        self.warn_rate = warn_rate
        self.fail_rate = fail_rate
        self.valid_count: int =0
        self._rejected: list[QuarantineRecord] = []

    @property
    def rejected_count(self) -> int:
        return len(self._rejected)

    @property
    def total_seen(self) -> int:
        return self.valid_count + self.rejected_count

    @property
    def error_rate(self) -> float:
        if self.total_seen == 0:
            return 0.0
        return self.rejected_count / self.total_seen

    @property
    def records(self) -> list[QuarantineRecord]:
        return list(self._rejected)

    def mark_valid(self) -> None:
        self.valid_count += 1

    def add_rejected(
        self,
        record_source: str,
        raw_payload: dict[str, Any] | str,
        error: Exception | str,
        source_vacancy_id: str | None = None,
    ) -> None:
        payload_str = (
            raw_payload
            if isinstance(raw_payload, str)
            else json.dumps(raw_payload, ensure_ascii=False, default=str)
        )
        self._rejected.append(
            QuarantineRecord(
                stage=self.stage,
                logical_date=self.logical_date,
                record_source=record_source,
                source_vacancy_id=source_vacancy_id,
                error_reason=str(error),
                raw_payload=payload_str,
            )
        )

    def check_circuit_breaker(self) -> bool:
        """Validate batch quality.

        Returns True if the warning threshold was exceeded (for alerting).
        Raises QuarantineThresholdExceeded if the failure threshold was breached.
        """
        if self.total_seen == 0:
            return False

        rate = self.error_rate
        if rate > self.fail_rate:
            raise QuarantineThresholdExceeded(
                f"Circuit breaker tripped at stage='{self.stage}': "
                f"{self.rejected_count}/{self.total_seen} records failed "
                f"({rate:.1%} > fail_rate {self.fail_rate:.1%})."
            )
        return rate > self.warn_rate

    def to_jsonl_bytes(self) -> bytes:
        lines = "\n".join(rec.to_json_line() for rec in self._rejected)
        return (lines + "\n").encode("utf-8") if lines else b""
