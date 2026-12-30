"""Verified collection plan, coverage of a plan and local PGN files."""

import io as text_io
from collections import defaultdict
from pathlib import Path

import chess
import chess.pgn

from chessvision.dataset import manifest as io
from chessvision.dataset.labeler import label
from chessvision.dataset.position_generator import checked, digest

from .squares import tone

# (category, name, moves in SAN, bottom side). "highlighted" keeps the last move
# marked on the board. The final group is reserved for the later measurement.
LINES = (
    ("start", "Başlangıç konumu", "", "white"),
    ("opening", "İtalyan açılışı", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6", "white"),
    ("opening", "Vezir gambiti", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Nbd7 e3 c6 Qc2", "white"),
    (
        "opening",
        "Sicilya, Najdorf",
        "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Qb6 Qd2",
        "white",
    ),
    (
        "opening",
        "Caro-Kann, ilerleme",
        "e4 c6 d4 d5 e5 Bf5 Nf3 e6 Be2 Nd7 O-O Ne7",
        "white",
    ),
    ("opening", "İngiliz açılışı", "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5 Bg2 Nb6", "white"),
    (
        "middlegame",
        "Philidor, uzun rok ve kale baskısı",
        "e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 "
        "Nxb5 cxb5 Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6",
        "white",
    ),
    (
        "middlegame",
        "Şah gambiti, şah f1'de",
        "e4 e5 f4 exf4 Bc4 Qh4+ Kf1 b5 Bxb5 Nf6 Nf3 Qh6 d3 Nh5 Nh4 Qg5 Nf5 c6 "
        "g4 Nf6 Rg1 cxb5 h4 Qg6 h5 Qg5 Qf3 Ng8",
        "white",
    ),
    (
        "middlegame",
        "Evans gambiti, vezirler kanatta",
        "e4 e5 Nf3 Nc6 Bc4 Bc5 b4 Bxb4 c3 Ba5 d4 exd4 O-O d3 Qb3 Qf6 e5 Qg6 Re1 "
        "Nge7 Ba3 b5 Qxb5 Rb8 Qa4 Bb6 Nbd2 Bb7 Ne4 Qf5 Bxd3 Qh5",
        "white",
    ),
    (
        "middlegame",
        "Grünfeld, atlar kenarda",
        "Nf3 Nf6 c4 g6 Nc3 Bg7 d4 O-O Bf4 d5 Qb3 dxc4 Qxc4 c6 e4 Nbd7 Rd1 Nb6 "
        "Qc5 Bg4 Bg5 Na4 Qa3 Nxc3 bxc3 Nxe4 Bxe7 Qb6 Bc4 Nxc3 Bc5 Rfe8+ Kf1",
        "white",
    ),
    (
        "middlegame",
        "İspanyol, kapalı sistem",
        "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Na5 Bc2 c5 "
        "d4 Qc7 Nbd2 cxd4 cxd4 Nc6 Nb3 a5 Be3 a4 Nbd2 Bd7",
        "white",
    ),
    (
        "middlegame",
        "Vezir gambiti, değişim",
        "d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5 Bg5 Be7 e3 c6 Bd3 Nbd7 Qc2 O-O Nf3 Re8 "
        "O-O Nf8 Rab1 a5 a3 Ng6 b4 axb4 axb4 Bd6",
        "white",
    ),
    (
        "middlegame",
        "Ejderha, şah b1'de",
        "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Bd7 "
        "O-O-O Rc8 Bb3 Ne5 h4 h5 Kb1 Nc4 Bxc4 Rxc4",
        "white",
    ),
    (
        "middlegame",
        "Fransız, açık şah kanadı",
        "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Qg4 Qc7 Qxg7 Rg8 Qxh7 cxd4 "
        "Ne2 Nbc6 f4 Bd7 Qd3 dxc3 Nxc3 a6",
        "white",
    ),
    (
        "middlegame",
        "Şah-Hint, kapalı merkez",
        "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Nd3 f5 "
        "Bd2 Nf6 f3 f4 c5 g5 Rc1 Ng6 Nb5 Rf7",
        "white",
    ),
    (
        "middlegame",
        "İki at, siyah şah e6'da",
        "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7 Kxf7 Qf3+ Ke6 Nc3 Nb4 O-O "
        "c6 d4 Bd6",
        "white",
    ),
    ("endgame", "Vezir sonu", "8/5pk1/3q2p1/7p/4Q2P/6P1/5PK1/8 w - - 0 1", "white"),
    ("endgame", "Kale sonu", "8/1R6/5k2/4p1p1/r7/4K1P1/5P2/8 w - - 0 1", "white"),
    ("endgame", "At ve fil", "8/2k5/1pn5/p2p4/P2P1B2/1P2K3/8/8 b - - 0 1", "white"),
    (
        "endgame",
        "İki kale ve hafif taşlar",
        "3r2k1/1b3p2/6p1/2N5/8/1P2B3/5PPP/R5K1 w - - 0 1",
        "white",
    ),
    (
        "endgame",
        "Vezir ve kaleler köşede",
        "k6r/pp6/8/3Q4/7q/8/PP6/K6R w - - 0 1",
        "white",
    ),
    (
        "black_bottom",
        "İskandinav",
        "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6 Nf3 Bf5 Bc4 e6 Bd2 c6",
        "black",
    ),
    (
        "black_bottom",
        "Nimzo-Hint",
        "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5 O-O Nc6 a3 Bxc3 bxc3 Qc7",
        "black",
    ),
    (
        "black_bottom",
        "Slav, uzun rok",
        "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5 e3 e6 Bxc4 Bb4 O-O Nbd7 Qb3 a5 "
        "Na2 Be7 Qxb7 Rb8 Qa6 Ra8",
        "black",
    ),
    (
        "black_bottom",
        "Pirc, beyaz uzun rok",
        "e4 d6 d4 Nf6 Nc3 g6 Be3 Bg7 Qd2 c6 f3 b5 O-O-O Qa5 Kb1 Nbd7 Bh6 Bxh6 Qxh6 Bb7",
        "black",
    ),
    (
        "black_bottom",
        "Kale ve at sonu",
        "2r5/4k3/n3p3/3pP3/1P1K4/3N4/8/6R1 b - - 0 1",
        "black",
    ),
    (
        "highlighted",
        "İskoç, son hamle işaretli",
        "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7",
        "white",
    ),
    (
        "highlighted",
        "Alekhine, son hamle işaretli",
        "e4 Nf6 e5 Nd5 d4 d6 c4 Nb6 exd6 cxd6 Nc3 g6 Be3 Bg7 Rc1 O-O b3 Nc6 d5 Ne5",
        "white",
    ),
    (
        "highlighted",
        "Benoni, kısa rok işaretli",
        "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6 e4 g6 Nf3 Bg7 Be2 O-O O-O",
        "white",
    ),
    (
        "highlighted",
        "Viyana, vezir hamlesi işaretli",
        "e4 e5 Nc3 Nc6 Bc4 Bc5 Qg4 g6 Qf3 Nf6 Nge2 d6 d3 Bg4 Qg3",
        "white",
    ),
    (
        "highlighted",
        "Kale hamlesi işaretli",
        "d4 d5 Nf3 Nf6 e3 e6 Bd3 c5 c3 Nc6 Nbd2 Bd6 O-O O-O dxc5 Bxc5 e4 Qc7 "
        "Qe2 Bd6 Re1",
        "white",
    ),
    ("final", "Petrov", "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5 Bd3 Be7", "white"),
    (
        "final",
        "Londra sistemi",
        "d4 d5 Bf4 Nf6 e3 c5 c3 Nc6 Nd2 e6 Ngf3 Bd6 Bg3 O-O Bd3 b6 Ne5 Bb7 f4",
        "white",
    ),
    (
        "final",
        "Katalan, siyah altta",
        "d4 Nf6 c4 e6 g3 d5 Bg2 Be7 Nf3 O-O O-O dxc4 Qc2 a6 Qxc4 b5 Qc2 Bb7 Bd2 Be4",
        "black",
    ),
    (
        "final",
        "Sicilya, Sveşnikov",
        "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5 Ndb5 d6 Bg5 a6 Na3 b5 Nd5 Be7 "
        "Bxf6 Bxf6 c3 O-O Nc2 Bg5",
        "white",
    ),
    (
        "final",
        "Benko, son hamle işaretli",
        "d4 Nf6 c4 c5 d5 b5 cxb5 a6 bxa6 g6 Nc3 Bxa6 e4 Bxf1 Kxf1 d6 g3 Bg7 Kg2 O-O",
        "white",
    ),
    (
        "final",
        "Hollanda, siyah altta",
        "d4 f5 g3 Nf6 Bg2 e6 Nf3 Be7 O-O O-O c4 d6 Nc3 Qe8 Re1 Qg6 e4 fxe4 Nxe4",
        "black",
    ),
    ("final", "Vezir ve at sonu", "8/6k1/4n1p1/1Q5p/8/2N4P/q5P1/7K w - - 0 1", "white"),
    (
        "final",
        "Kale ve fil sonu",
        "8/3k4/2b1p3/1r1p4/3K1P2/R2B4/6P1/8 w - - 0 1",
        "white",
    ),
    ("final", "Piyon sonu", "8/8/2k1p3/1p1p1p2/1P1P1P2/2K1P3/8/8 b - - 0 1", "black"),
    (
        "final",
        "Ağır taşlar",
        "2r3k1/5ppp/8/1q6/8/4R3/1Q3PPP/6K1 w - - 0 1",
        "white",
    ),
)
MARKED = ("highlighted",)
FINAL_MARKED = ("Benko, son hamle işaretli",)


def _build(moves: str) -> chess.Board:
    if "/" in moves:
        return checked(moves)
    board = chess.Board()
    for san in moves.split():
        board.push_san(san)
    return checked(board.fen()) if not board.move_stack else board


def game_key(board: chess.Board) -> str:
    """Same start and same moves give the same key, however they were entered."""
    moves = " ".join(m.uci() for m in board.move_stack)
    return digest(f"{board.root().fen()} {moves}")


def plan() -> list[dict]:
    """Legal positions with everything needed to label a screenshot of them."""
    rows, counts = [], defaultdict(int)
    for category, name, moves, bottom in LINES:
        board = _build(moves)
        if not board.is_valid():
            raise ValueError(f"Invalid planned position: {name}")
        counts[category] += 1
        last = board.move_stack[-1] if board.move_stack else None
        marked = category in MARKED or name in FINAL_MARKED
        rows.append(
            dict(
                id=f"{category}_{counts[category]:02d}",
                category=category,
                purpose="final" if category == "final" else "training",
                name=name,
                fen=board.fen(),
                orientation=bottom,
                highlighted=sorted(
                    chess.square_name(s) for s in (last.from_square, last.to_square)
                )
                if marked
                else [],
                moves="" if "/" in moves else moves,
                position_id=digest(board.board_fen()),
                game_id=game_key(board),
            )
        )
    if len({r["position_id"] for r in rows}) != len(rows):
        raise ValueError("The plan repeats a piece placement")
    return rows


def cells(fen: str) -> list[tuple[str, str, str]]:
    """(square, class, light or dark) for all 64 squares, a1 first."""
    board = chess.Board(fen)
    return [(name, label(board, name).name, tone(name)) for name in chess.SQUARE_NAMES]


def legal(fen: str) -> chess.Board:
    """Complete FEN with a readable reason when it is refused."""
    try:
        return checked(" ".join(fen.split()))
    except ValueError as exc:
        raise ValueError(f"FEN refused: {exc}") from exc


def read_pgn(path: Path, limit=500) -> list[dict]:
    """Games of a local file. Broken games are reported, never repaired."""
    data = path.read_bytes()
    if len(data) > 20 * 2**20:
        raise ValueError("PGN file is larger than 20 MiB")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    stream, games = text_io.StringIO(text), []
    while len(games) < limit:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        if game.errors:
            raise ValueError(f"Illegal move in game {len(games) + 1}: {game.errors[0]}")
        start = game.board()
        moves = [m.uci() for m in game.mainline_moves()]
        games.append(
            dict(
                title=" - ".join(game.headers.get(k, "?") for k in ("White", "Black")),
                event=game.headers.get("Event", "?"),
                start=start.fen(),
                moves=moves,
                game_id=digest(f"{start.fen()} {' '.join(moves)}"),
            )
        )
    if not games:
        raise ValueError("No game in this PGN file")
    return games


def position_at(game: dict, ply: int) -> chess.Board:
    if not 0 <= ply <= len(game["moves"]):
        raise ValueError(f"Ply must be between 0 and {len(game['moves'])}")
    board = chess.Board(game["start"])
    for uci in game["moves"][:ply]:
        board.push_uci(uci)
    return board


def to_pgn(rows: list[dict]) -> str:
    """One game per position. Its last move leads exactly to the planned FEN."""
    out = []
    for r in rows:
        game = chess.pgn.Game()
        game.headers["Event"] = f"ChessVision {r['id']}"
        game.headers["Site"] = "?"
        game.headers["White"] = r["name"]
        game.headers["Black"] = f"{r['orientation']} bottom"
        game.headers["Result"] = "*"
        if r["moves"]:
            board, node = chess.Board(), game
            for san in r["moves"].split():
                move = board.push_san(san)
                node = node.add_variation(move)
        elif r["category"] != "start":
            game.setup(chess.Board(r["fen"]))
        out.append(str(game))
    return "\n\n".join(out) + "\n"


def guide(rows: list[dict]) -> str:
    """Turkish instructions with one table row per screenshot."""

    def table(items):
        lines = [
            "| Kimlik | Konum | Alttaki taraf | İşaretli kareler | FEN |",
            "|---|---|---|---|---|",
        ]
        side = dict(white="beyaz", black="**siyah**")
        lines += [
            f"| {r['id']} | {r['name']} | {side[r['orientation']]} | "
            f"{' '.join(r['highlighted']) or '-'} | `{r['fen']}` |"
            for r in items
        ]
        return "\n".join(lines)

    training = [r for r in rows if r["purpose"] == "training"]
    final = [r for r in rows if r["purpose"] == "final"]
    return f"""# Konum toplama kılavuzu

Bu konumları **çevrimdışı veya izinli bir analiz tahtasında** açın. Devam eden \
bir maçta kullanmayın. Tema ve taş çizimi referans görüntüyle aynı olmalıdır.

## Adımlar

1. `python -m chessvision specialist collect` komutuyla Studio'yu açın.
2. Analiz tahtasını ekranda görünür bırakın. Studio penceresi tahtanın \
üstüne gelmesin.
3. **R** ile tahtanın bulunduğu alanı bir kez seçin. Dört yanda \
birkaç piksel boşluk bırakın.
4. **T** ile sıradaki planlı konumu seçin. FEN panoya kopyalanır. \
Analiz tahtasına yapıştırın.
5. "Alttaki taraf" siyahsa analiz tahtasını çevirin.
6. İşaretli kareler varsa son hamleyi tahtada oynayarak sarı vurguyu görünür yapın. \
`positions.pgn` dosyasını açıp son hamleye gitmek en kolay yoldur.
7. İmleci tahtanın dışına alın. Ok, seçili kare ve sürüklenen taş kalmasın.
8. **SPACE** ile görüntüyü alın.
9. **V** ile etiketleri açın, 64 kareyi gözle karşılaştırın, yeniden \
**V** ile onaylayın.
10. **ENTER** ile kabul edin. Hata yaptıysanız **U** geri alır.

Farklı pencere boyutlarında en az iki, farklı zamanlarda en az iki oturum toplayın. \
Aynı konumu aynı boyutta yinelemek yeni bilgi eklemez.

## Eğitim konumları ({len(training)})

{table(training)}

## Son ölçüm için ayrılan konumlar ({len(final)})

Bunları **ayrı bir oturumda** toplayın: `specialist collect --purpose final`. Eğitimde \
kullanılmazlar. Program aynı konumun iki tarafa birden girmesini engeller. Mümkünse \
eğitimde hiç kullanmadığınız bir pencere boyutu seçin. Aynı boyutta kareler \
eğitimdekilerle piksel piksel aynı olur ve ölçüm genellemeyi göstermez.

{table(final)}
"""


def write_plan(folder: Path) -> dict:
    rows = plan()
    io.write(folder / "positions.json", rows)
    io.atomic(folder / "positions.pgn", to_pgn(rows).encode())
    io.atomic(folder / "toplama_kilavuzu.md", guide(rows).encode())
    return dict(
        training=sum(r["purpose"] == "training" for r in rows),
        final=sum(r["purpose"] == "final" for r in rows),
        missing=missing_pairs([r["fen"] for r in rows if r["purpose"] == "training"]),
        folder=str(folder),
    )


def missing_pairs(fens: list[str]) -> list[str]:
    """Class and square color combinations that no position contains."""
    from chessvision.dataset.classes import CLASSES

    seen = {(name, tone) for fen in fens for _, name, tone in cells(fen)}
    return [
        f"{c.name}/{tone}"
        for c in CLASSES
        for tone in ("light", "dark")
        if (c.name, tone) not in seen
    ]
