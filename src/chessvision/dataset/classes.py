"""Stable external contract for class IDs. Never derive order from folders."""

from dataclasses import asdict, dataclass

VERSION = "1.0"


@dataclass(frozen=True)
class Category:
    id: int
    name: str
    turkish: str
    symbol: str | None


CLASSES = (Category(0, "empty", "Boş", None),) + tuple(
    Category(
        1 + 6 * side + i,
        f"{color}_{piece}",
        f"{tr} {local}",
        symbol.lower() if side else symbol,
    )
    for side, (color, tr) in enumerate((("white", "Beyaz"), ("black", "Siyah")))
    for i, (piece, local, symbol) in enumerate(
        (
            ("pawn", "piyon", "P"),
            ("knight", "at", "N"),
            ("bishop", "fil", "B"),
            ("rook", "kale", "R"),
            ("queen", "vezir", "Q"),
            ("king", "şah", "K"),
        )
    )
)


def category(value: int | str | None) -> Category:
    """Look up a numeric ID, stable English label, FEN letter or empty None."""
    for item in CLASSES:
        if (
            (type(value) is int and item.id == value)
            or value == item.symbol
            or value == item.name
        ):
            return item
    raise ValueError(f"Invalid class: {value!r}")


def registry() -> dict:
    return dict(mapping_version=VERSION, classes=[asdict(c) for c in CLASSES])
