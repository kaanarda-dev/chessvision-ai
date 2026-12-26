"""Immutable messages between the window and the analysis thread."""

from dataclasses import dataclass, field

from .engine_config import SearchLimits
from .evaluation import Score
from .position import AnalysisPosition, Ending
from .principal_variation import Candidate


@dataclass(frozen=True)
class AnalysisRequest:
    id: int
    revision: int  # Grows only when the position changes, not the settings.
    position: AnalysisPosition
    limits: SearchLimits


@dataclass(frozen=True)
class AnalysisResult:
    request: AnalysisRequest
    lines: tuple[Candidate, ...] = ()
    nodes: int = 0
    nps: int = 0
    time_ms: float = 0.0
    hashfull: int = 0  # Per thousand.
    final: bool = False
    cached: bool = False
    ending: Ending | None = None
    claims: tuple[str, ...] = ()
    first_ms: float | None = None  # Request to first usable lines.
    engine: str = ""

    @property
    def best(self) -> Candidate | None:
        return self.lines[0] if self.lines else None

    @property
    def depth(self) -> int:
        """The depth that every shown line has reached."""
        return min((c.depth for c in self.lines), default=0)

    @property
    def score(self) -> Score | None:
        if self.ending:
            return Score("end", self.ending.winner)
        return self.best.score if self.best else None

    def remark(self) -> str:
        """Why the search ended earlier than the wanted depth."""
        wanted = self.request.limits.depth
        if self.final and self.lines and wanted and self.depth < wanted:
            return f"ended at depth {self.depth} of {wanted}"
        return ""

    def report(self) -> str:
        """Plain ASCII text for the clipboard and the command line."""
        limits, board = self.request.limits, self.request.position
        out = [f"FEN: {board.fen}"]
        if self.ending:
            return "\n".join([*out, f"Result: {self.ending.text}"])
        out.append(
            f"{self.engine}, {limits.preset} ({limits.describe()}), "
            f"scores from White's side" + ("" if self.final else ", NOT FINISHED")
        )
        for c in self.lines:
            out.append(
                f"{c.rank}. {c.san[0]} ({c.move})  {c.score.text()}  "
                f"depth {c.depth}/{c.seldepth}  {' '.join(c.words())}"
            )
        if self.claims:
            out.append(f"May be claimed: {', '.join(self.claims)}")
        return "\n".join(out)


@dataclass(frozen=True)
class EngineIdentity:
    name: str = ""
    author: str = ""
    release: str = ""
    network: str = ""
    options: dict[str, str] = field(default_factory=dict)  # name to description
    ranges: dict[str, tuple[int, int]] = field(default_factory=dict)
