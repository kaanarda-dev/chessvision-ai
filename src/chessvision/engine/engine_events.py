"""States of the engine side, separate from vision and from game tracking."""

from dataclasses import dataclass
from enum import StrEnum


class EngineState(StrEnum):
    NOT_INSTALLED = "NOT_INSTALLED"
    INITIALIZING = "INITIALIZING"
    READY = "READY"
    WAITING_FOR_POSITION = "WAITING_FOR_POSITION"
    ANALYZING = "ANALYZING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    PAUSED = "PAUSED"
    ERROR = "ERROR"
    RESTARTING = "RESTARTING"
    STOPPED = "STOPPED"


MEANING = {
    EngineState.NOT_INSTALLED: "Stockfish is not installed. See page 4.",
    EngineState.INITIALIZING: "The engine is starting.",
    EngineState.READY: "Nothing is analyzed. Press G to start.",
    EngineState.WAITING_FOR_POSITION: "Waiting for a verified position.",
    EngineState.ANALYZING: "The engine is thinking.",
    EngineState.COMPLETED: "The search is finished.",
    EngineState.CANCELLED: "Stopped by you. The lines may be shallow.",
    EngineState.PAUSED: "Analysis is off. Press G to start.",
    EngineState.ERROR: "The engine failed. Press 9 to restart it.",
    EngineState.RESTARTING: "The engine is started again.",
    EngineState.STOPPED: "The engine is closed.",
}


@dataclass(frozen=True)
class EngineEvent:
    """One line of the diagnostics page. Never holds a personal path."""

    time: float
    text: str
    failed: bool = False
