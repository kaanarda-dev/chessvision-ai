# ChessVision AI

**A computer vision study: find a digital chessboard, recognize the pieces with a CNN written and trained from scratch, follow the game with legal chess rules and analyze it offline with Stockfish 19. Every claim is measured, including the failures.**

[![CI](https://github.com/kaanarda-dev/chessvision-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kaanarda-dev/chessvision-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV 5](https://img.shields.io/badge/OpenCV-5-5C3EE8?logo=opencv&logoColor=white)
![Status: in development](https://img.shields.io/badge/status-in%20development-orange)

[Türkçe README](README.tr.md) · [Status](docs/PROJECT_STATUS.md) · [Architecture](docs/ARCHITECTURE.md) · [Experiments](docs/EXPERIMENTS.md) · [Changelog](CHANGELOG.md) · [Fair play](#fair-play)

![Synthetic scene with a detected chessboard](docs/images/detection.png)

| Best model on… | Pieces read correctly | Boards read without any error |
|---|---:|---:|
| Synthetic boards, known piece designs | 100% | 200 / 200 |
| Synthetic boards, **new** piece designs | 81.6% | 44 / 200 |
| **Real screenshots**, verified board position | 76.9% | **0 / 15** |
| **Real screenshots**, fully automatic | 60.4% | **0 / 15** |

A perfect synthetic score did not survive contact with real images. The project explains why, with controlled experiments. These rows describe the general model. A separate model trained for [one board theme](#specialist-dataset-and-model-phase-84) powers live recognition.

## Overview

ChessVision AI is a Windows desktop project that turns a picture of a digital chessboard into structured data. It covers the whole path: screen acquisition, board detection, grid extraction, synthetic dataset generation, augmentation, a CNN written from scratch, controlled training experiments, live recognition for one board theme, game tracking with FEN and PGN, and local engine analysis.

**Motivation.** The project is an engineering study in classical computer vision and deep learning. Every stage is measured, documented and tested, and the model does not use pretrained weights. It is meant for chess education, offline analysis and permitted research.

## Fair play

Use ChessVision AI for study, analysis boards and finished games. **Do not use it during a game against another person.** Online platforms and tournaments prohibit engine help while a game is running.

- The application never makes moves and never controls the mouse or keyboard.
- Screen capture and engine analysis are off at startup and begin only when you start them.
- Analyzing a tracked game asks for a second confirmation the first time.
- The software cannot know whether a game is still running. Following the rules of a platform is the user's responsibility.

## Status

Version 0.11.1. The project is **not production-ready**.

| Area | State |
|---|---|
| Screen capture, board detection, grid extraction | Implemented |
| Synthetic dataset and augmentation | Implemented |
| CNN and three controlled experiments | Completed |
| Reserved synthetic test split | Measured once with the selected model |
| Unseen synthetic piece styles | Measured, weak generalization |
| Real screenshots | Measured on 15 boards, not usable yet |
| Live recognition window for one theme | Implemented, measured offline, tried by hand |
| Game tracking, FEN and PGN with legal chess rules | Implemented, measured offline, one manual demonstration |
| Engine analysis with Stockfish 19 | Implemented, tested with the real engine, not tried together with a physical screen |

### Highlights

- Custom CNN with **1,176,557** trainable parameters and 13 classes
- **6,500** synthetic squares from legal positions, 10 board themes and 5 original piece styles
- Three experiments with identical initial weights, sample order and learning rates
- Resumable training that reproduces an uninterrupted run exactly on the same machine
- Frozen references, stored raw outputs and a control condition that separates causes of error
- Local Stockfish 19 analysis that receives only positions validated by the chess rules
- 697 passing tests and 98% coverage, see [Tests](#tests)

## How it works

### Computer vision pipeline

```mermaid
flowchart LR
    A[Screen capture<br/>MSS, BGR] --> B[Candidates<br/>edges, contours, projections]
    B --> C[Validation<br/>geometry, grid, colors]
    C --> D[Tracking<br/>local, then full search]
    D --> E[Grid extraction<br/>8 x 8, orientation]
    E --> F[64 RGB squares<br/>64 x 64]
    F --> G[Piece classification<br/>temporal filter]
    G --> H[Legal move search<br/>FEN, history, PGN]
    H --> I[Stockfish over UCI<br/>only when started]
```

Boards must be fully visible and aligned with the image axes. In a synthetic evaluation of version 0.2.0 with 300 boards and 150 negative scenes, detection produced 299 true positives, 1 miss and no false positives. The mean IoU of matches was 0.998.

| Detection diagnostics | Grid extraction |
|---|---|
| ![Candidate lines and component scores](docs/images/diagnostics.png) | ![Extracted grid with coordinates](docs/images/grid.png) |
| **Square inspector** | **64 extracted squares** |
| ![One square in original, standard and gray form](docs/images/inspector.png) | ![All squares of a board](docs/images/squares.png) |

### Machine learning pipeline

```mermaid
flowchart LR
    P[Legal positions<br/>python-chess] --> R[Procedural renderer<br/>10 themes, 5 styles]
    R --> S[Labeled squares<br/>13 classes]
    S --> Q[Audit<br/>leakage, hashes, balance]
    Q --> T[Train 4,550]
    Q --> V[Validation 975]
    Q --> X[Test 975]
    T --> U[Augmentation<br/>train only]
    U --> M[ChessVisionNetV1]
    V --> K[Epoch and model selection]
    M --> K
    K --> Z[One final measurement]
    X --> Z
```

### Dataset

Positions come from legally replayed games. Boards and pieces are drawn by code, so labels are exact and no third-party artwork is used. All squares of one game stay in the same split. The audit found no exact duplicate across splits and recorded 148 visually similar pairs for review.

| Split | Squares | Per class |
|---|---:|---:|
| Train | 4,550 | 350 |
| Validation | 975 | 75 |
| Test | 975 | 75 |

![Thirteen classes in five piece styles](docs/assets/dataset_samples.png)

Augmentation has six deterministic profiles. A silhouette check rejects views that would cut or erase the piece.

![Augmentation profiles applied to a white knight](docs/assets/augmentation_examples.png)

### ChessVisionNetV1

```mermaid
flowchart LR
    I[3 x 64 x 64] --> B1[Block 1<br/>32 x 32 x 32]
    B1 --> B2[Block 2<br/>64 x 16 x 16]
    B2 --> B3[Block 3<br/>128 x 8 x 8]
    B3 --> B4[Block 4<br/>256 x 8 x 8]
    B4 --> G[Global average pool<br/>256]
    G --> D[Dropout 0.25]
    D --> L[Linear<br/>13 logits]
```

Each block contains two 3 × 3 convolutions with batch normalization and ReLU. Blocks 1–3 end with max pooling. One square needs 211 million multiply-add operations.

### Training

The only variable is the augmentation profile. Shared settings: AdamW, learning rate 0.001 with cosine annealing, weight decay 0.0001 on convolution and linear weights, batch size 64, 30 epochs, seed 42, full float32. The model is chosen by validation macro F1, then by validation loss. This rule was fixed before training.

## Results

> [!IMPORTANT]
> The numbers in this table come from **synthetic** squares that share themes and piece styles with the training data. They are not real-world accuracy. See [Real screenshots](#real-screenshots-phase-83).

| Metric | A: NONE | B: LIGHT | C: STANDARD |
|---|---:|---:|---:|
| Synthetic validation accuracy | 100% | 100% | 100% |
| Synthetic validation macro F1 | 1.000 | 1.000 | 1.000 |
| Validation loss | 0.000254 | 0.000231 | 0.000159 |
| Selected epoch | 30 | 30 | 28 |
| Training time, RTX 4050 Laptop | 1 min 46 s | 1 min 46 s | 1 min 49 s |

- **The validation split is saturated.** It cannot show which augmentation profile is better. The loss differences come from a single seed.
- **Experiment C** was selected by the loss rule and measured once on the reserved test split: 0 errors in 975 synthetic squares.
- **The task is not trivial.** A nearest-neighbor search on raw pixels reaches 67.90% on the validation split.

| Validation loss | Validation confusion matrix, experiment C |
|---|---|
| ![Validation loss of the three experiments](docs/images/phase7_val_loss.png) | ![Validation confusion matrix](docs/images/phase7_confusion_matrix.png) |

![Validation accuracy of the three experiments](docs/images/phase7_val_accuracy.png)

![Training loss of the three experiments](docs/images/phase7_train_loss.png)

Figure labels are in Turkish: *Eğitim* is training, *Doğrulama* is validation, *kayıp* is loss and *doğruluk* is accuracy. Details: [Phase 7 report](docs/faz_7_raporu.md) and [test report](docs/faz_8_1_raporu.md), both in Turkish.

### Unseen artwork (Phase 8.2)

Five new original piece styles and five new board themes were drawn after training. The same 200 new positions were rendered in four matched domains, 800 boards in total. The models were not changed. Each cell shows **accuracy on occupied squares / boards read without any error**.

| Domain | A: NONE | B: LIGHT | C: STANDARD |
|---|---:|---:|---:|
| D1 known pieces, known themes | 100% / 100% | 100% / 100% | 100% / 100% |
| D2 **new pieces**, known themes | 64.7% / 0.0% | 70.6% / 2.5% | 82.2% / 20.5% |
| D3 known pieces, **new themes** | 100% / 100% | 100% / 100% | 100% / 100% |
| D4 **new pieces, new themes** | 65.8% / 1.0% | 71.7% / 4.0% | 81.6% / 22.0% |

- New board themes alone caused no errors. **New piece shapes are the weakness.**
- Results depend strongly on the style. Model C ranges from 63.1% to 98.8% on D4.
- C degrades least, but each profile was trained with one seed only, so this does not prove that its augmentation is better.
- These boards are synthetic and perfectly aligned.

![Known and new piece styles](docs/images/phase_8_2_styles.png)

![Occupied-square accuracy by domain](docs/images/phase_8_2_occupied.png)

```powershell
& $py -m chessvision evaluate styles --generate
& $py -m chessvision evaluate styles --validate
& $py -m chessvision evaluate styles --run
& $py -m chessvision evaluate styles --report
& $py -m chessvision evaluate styles --inspect
```

`--run` needs a finished Phase 7 training run. Details in Turkish: [Phase 8.2 report](docs/faz_8_2_raporu.md).

### Real screenshots (Phase 8.3)

Fifteen real board screenshots with 6 piece designs and 7 board themes were annotated, frozen and then measured. The images contain third-party graphics, so they stay on the author's machine and are **not published here**.

```mermaid
flowchart LR
    S[Real screenshot] --> V[Verified board box] --> A[Classifier only]
    S --> D[Automatic detector] --> E[End to end]
    S --> K[Its empty squares<br/>+ known piece designs] --> C[Control]
```

| Accuracy on occupied squares | A: NONE | B: LIGHT | C: STANDARD |
|---|---:|---:|---:|
| Control: known designs on real backgrounds, 35 boards | 100% | 100% | 99.0% |
| Classifier only, verified box | 45.0% | 50.4% | **76.9%** |
| End to end, automatic box | 36.7% | 41.2% | **60.4%** |
| Boards without any error, both cases | 0 / 15 | 0 / 15 | 0 / 15 |

![Occupied-square accuracy from synthetic to real images](docs/images/phase_8_3_gap.png)

*Left to right: synthetic known style, synthetic new style, known pieces on real backgrounds, real boards with a verified box, real 3×3 previews, real boards end to end.*

- **Piece design is the main limit.** Known designs stay readable on the same real backgrounds, so geometry, resizing and normalization are not the main cause. Model C recognized 1 of 15 black kings.
- **Phantom pieces.** On one stone texture, model C reads every empty square as a piece. Phase 8.2 did not reveal this.
- **Detection** found 12 of 15 boards, with a mean IoU of 0.9985 when it succeeded. The 3 misses explain the whole drop from 76.9% to 60.4%.
- **Speed:** 59 ms median from detection to classes on an RTX 4050 laptop, about 17 boards per second by calculation. No live frame rate was measured.

> [!WARNING]
> All 15 boards show the **starting position**. The 960 squares are not independent observations, and this result says nothing certain about real games.

Details in Turkish: [Phase 8.3 report](docs/faz_8_3_raporu.md).

```powershell
# Needs your own archives of screenshots, see README.tr.md
& $py -m chessvision evaluate real --import
& $py -m chessvision evaluate real --annotate
& $py -m chessvision evaluate real --validate
& $py -m chessvision evaluate real --run
& $py -m chessvision evaluate real --inspect
```

## Technical stack

| Purpose | Technology |
|---|---|
| Language | Python 3.12 |
| Vision | OpenCV, NumPy |
| Screen capture | MSS |
| Deep learning | PyTorch, optional CUDA |
| Chess rules, FEN and PGN | python-chess |
| Engine | Stockfish 19 over UCI, installed separately |
| Figures | Matplotlib |
| Quality | pytest, pytest-cov, Ruff, GitHub Actions |

## Installation

Requirements: Windows 11, Python 3.12 and Git.

```powershell
git clone https://github.com/kaanarda-dev/chessvision-ai.git
cd chessvision-ai
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
```

Then choose **one** installation.

```powershell
# CPU, enough for the application, dataset tools and all tests
& $py -m pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU, a download of about 2.3 GB
& $py -m pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cu132
```

Use `-e "."` for the application without machine learning. Check the result:

```powershell
& $py -m pip check
& $py -m chessvision --version
& $py -m chessvision model check-device
```

`check-device` runs a real calculation. `--device auto` falls back to the CPU with a warning when CUDA does not work.

## Usage

### Live preview

```powershell
& $py -m chessvision
& $py -m chessvision --list-monitors
& $py -m chessvision --monitor 1 --fps 30
```

**Capture is off at startup** and begins only when you press Space. Frames are processed locally and are written to disk only with S, K or E. Screen content is never sent over the network. The only download is the engine, when you run `engine --install`.

| Key | Action | Key | Action |
|---|---|---|---|
| Space | Start or pause capture | D | Toggle board detection |
| Q, Esc | Quit | V | Detection diagnostics |
| S | Save the frame | B | Show the detected board |
| G | Grayscale preview | T | Reset tracking |
| H | Performance panel | K | Save the validated board |
| R | Select a region | I | Toggle the grid |
| F | Full monitor | O | Flip orientation |
| M | Next monitor | C | Coordinates |
| +, − | Zoom | P | Square inspector |
| E | Export board and squares | J | Show all 64 squares |

### Dataset

```powershell
& $py -m chessvision dataset generate --profile smoke --seed 42      # 260 squares
& $py -m chessvision dataset generate --profile pilot --seed 314159  # 6,500 squares
& $py -m chessvision dataset validate
& $py -m chessvision dataset stats
& $py -m chessvision dataset inspect
```

Each generation creates a new version folder, and later commands use the latest one unless `--version` is given. The default location is `data/datasets`. When the project is inside a OneDrive folder, generated files go to `%LOCALAPPDATA%\ChessVision` instead.

### Augmentation

```powershell
& $py -m chessvision augment validate
& $py -m chessvision augment preview --preset standard
& $py -m chessvision augment gallery
```

### Model and training

```powershell
& $py -m chessvision model summary        # build ChessVisionNetV1
& $py -m chessvision model forward-test
& $py -m chessvision train --all          # experiments A, B and C
& $py -m chessvision train --status
& $py -m chessvision train --resume RUN_ID
& $py -m chessvision train --report
```

`--all` always starts a new run. Settings are in [ml.yaml](ml.yaml). Each experiment writes `best.pt`, `last.pt`, history, metrics and figures to the `experiments` folder.

**Weights and datasets are not in this repository.** They are generated locally with the commands above. A new pilot has a new version name, which is part of its seeds, so its images and results will not be identical to the reported ones.

### Specialist dataset and model (Phase 8.4)

The general model reads new piece designs poorly. These tools collect data for **one** board theme and train a separate model for it.

```powershell
& $py -m chessvision specialist reference --image board.png   # geometry, colors, gallery
& $py -m chessvision specialist positions                     # 31 + 10 verified positions, PGN, guide
& $py -m chessvision specialist collect                       # Dataset Studio, opens with capture off
& $py -m chessvision specialist render                        # draws remaining training positions, marked as drawn
& $py -m chessvision specialist stats
& $py -m chessvision specialist validate --export
& $py -m chessvision specialist train                         # freezes a protocol, trains six runs, selects
& $py -m chessvision specialist evaluate --final              # opens the reserved boards, works once
& $py -m chessvision specialist results                       # inspector with stored predictions
```

Every board needs a legal FEN and a manual review. Accepted files are never overwritten. Positions are split before augmentation, and ten positions are reserved for the final measurement. Use it with analysis boards and finished games, not during live games. Screenshots stay on your computer.

One measurement on ten reserved real boards of this theme (640 squares, 84 of them different, 640 px wide):

| Method | Squares | Pieces | Exact boards |
|---|---:|---:|---:|
| General model C | 607 / 640 | 186 / 219 | 0 / 10 |
| Trained from scratch, each of 3 seeds | 640 / 640 | 219 / 219 | 10 / 10 |
| Fine-tuned from model C, each of 3 seeds | 640 / 640 | 219 / 219 | 10 / 10 |
| Template matching | 640 / 640 | 219 / 219 | 10 / 10 |

This holds for one theme, one piece design and one board size. Ten boards do not prove general or error-free recognition, and they cannot rank the specialist methods.

Settings are in [specialist.yaml](specialist.yaml). Details in Turkish: [dataset](docs/faz_8_4_1_raporu.md), [model](docs/faz_8_4_2_raporu.md).

### Live recognition (Phase 9)

```powershell
& $py -m chessvision live                        # opens ready, capture starts with SPACE
& $py -m chessvision live --backend template     # CPU template matching
& $py -m chessvision live --replay FOLDER        # images or a video, prints JSON
& $py -m chessvision live --evaluate transitions # drawn sequences, no screen capture
```

The window shows the captured board, the recognized position in the project's own artwork, and diagnostics. A position counts as confirmed only after the same reading held for 3 frames and 150 ms without motion or doubt. Predictions are never repaired with chess rules, and no moves are suggested.

Measured with pictures from memory on an RTX 4050 laptop while every picture showed another position. **Physical screen capture is not included.**

| Backend | Recognitions per second | Median latency |
|---|---:|---:|
| Specialist CNN, GPU | 23.2 | 50 ms |
| Template matching, CPU | 18.4 | 71 ms |
| Specialist CNN, CPU | 6.7 | 182 ms |

Ten drawn sequences with moves, drags, occlusion and resizing gave no false confirmation. They were drawn from training boards and also used to choose thresholds, so they are no independent proof. It works only for the specialist theme and needs the local model. [Report in Turkish](docs/faz_9_raporu.md).

### Game tracking (Phase 10)

![Tracking page with project artwork](docs/images/tracking.png)

Every confirmed board is explained by the smallest legal story: the same position, one legal move, one step back, a known position, and only then one missed position or a new branch. If several stories fit, the program asks. If none fits, it keeps the last valid position and says so. The rules never change what the network read.

```powershell
& $py -m chessvision live                              # 2 opens the tracking page, W starts a game
& $py -m chessvision track inspect                     # step through built-in stories, no capture
& $py -m chessvision track inspect --pgn game.pgn      # or --session session.json
& $py -m chessvision track evaluate stress             # random games with injected faults
```

A picture shows only the first FEN field. Games that start from the standard position or from a full FEN get all six fields. Otherwise unknown fields stay marked with `?` until you supply them. Sessions are saved as local JSON without pictures, and games export as PGN with their variations.

| Offline measurement | Result |
|---|---:|
| Random games with faults: accepted transitions that match the truth | 24,199 of 24,209 |
| Wrong readings that entered a game | 0 of 899 |
| Drawn boards through detection, network and rules: correct full FEN | 488 of 488 |
| Move check, median and p95 | 0.54 ms, 1.02 ms |

The random games contain no pictures, and the drawn boards use pieces cut from training boards, so neither is evidence for a physical screen. All ten wrong transitions happened where positions were skipped or an identical placement occurred twice. [Report in Turkish](docs/faz_10_raporu.md).

#### Result badges and doubtful boards (0.11.1)

![Mate below result badges, original artwork](docs/images/checkmate.png)

Result badges cross the edge of a square, which looked like a held piece and kept the final position unconfirmed forever. Small foreign shapes are now told apart from held pieces. Such a board is never called confirmed. It enters the game only if exactly one legal move fits every visible square, and that move is labeled as assisted. On drawn boards 60 of 60 mates below badges were read correctly, and none of 56 pieces held near a target was accepted. The fix is not yet verified on a physical screen.

`S` saves a local diagnosis, and `live --diagnose FOLDER` repeats it without a screen.

### Engine analysis (Phase 11)

![Engine page with original artwork](docs/images/engine.png)

A local Stockfish 19 analyses the tracked game, or a FEN or PGN entered by hand. It receives only positions validated by the chess rules, never raw network output. Analysis starts only when the user asks for it. It is meant for analysis boards, study and finished games, not for a game in progress.

```powershell
& $py -m chessvision engine --install     # official release, SHA-256 checked
& $py -m chessvision engine --status
& $py -m chessvision engine --analyze --fen "<FEN>" --depth 15 --multipv 3
& $py -m chessvision live --page 6        # or start_engine.cmd, capture and analysis start switched off
```

The engine goes to `data/engines`, or to `%LOCALAPPDATA%\ChessVision\engines` when the project is inside OneDrive. Git ignores both.

`G` starts and stops, `P` changes the preset, `L` the number of candidate moves, `V`, `Z` and `X` walk through a line, `I` imports a FEN or PGN. Page 7 shows engine diagnostics.

| Threads | Million nodes/s | Cores used | Move check with live recognition |
|---:|---:|---:|---:|
| 1 | 0.84 | 0.96 | 0.6 ms |
| 2 | 1.55 | 1.91 | 0.6 ms |
| **4 (default)** | 2.67 | 3.90 | 0.7 ms |
| 6 | 3.54 | 5.87 | 1.1 ms |

Measured on one laptop with an i5-12450H, 256 MiB hash and one-second searches. After a position change the first lines arrive in 24 ms (median). The live load test fed images from memory, not from a screen. Details are in the [Phase 11 report](docs/faz_11_raporu.md) (Turkish).

### Reproducibility

- Seeds, dataset signature, settings, package versions and model fingerprints are stored with each run.
- Sample order and augmentation depend only on seed, dataset version, sample and epoch.
- Evaluation data is frozen before the first prediction. Raw outputs are kept, so tables and figures need no new inference.
- Repeating the Phase 8.2 and 8.3 measurements gave identical metric files on the same machine.

## Architecture

```mermaid
flowchart TB
    subgraph App[Application, no PyTorch]
        capture --> detection --> grid --> visualization
    end
    subgraph Live[Live analysis, no PyTorch in tracking and engine]
        live --> tracking --> engine
        engine -. UCI .-> SF[(Stockfish 19<br/>separate process)]
    end
    subgraph Data[Data tools, no PyTorch]
        dataset --> augmentation
    end
    subgraph ML[ml, PyTorch]
        mldata[data] --> training
        models --> training
        models --> diagnostics
    end
    augmentation --> mldata
    grid --> live
    specialist[specialist<br/>one theme] --> live
    models --> live
```

| Path | Responsibility |
|---|---|
| `src/chessvision/capture`, `processing` | Screen acquisition and image conversion |
| `src/chessvision/detection`, `grid` | Board localization and square extraction |
| `src/chessvision/visualization` | Preview windows and overlays |
| `src/chessvision/dataset`, `augmentation` | Generation, audit, loading and transforms |
| `src/chessvision/ml` | Model, data adapters, diagnostics and training |
| `src/chessvision/evaluation` | Unseen artwork, frozen boards, metrics, inspectors and the real-image evaluation |
| `tests` | Automated tests with synthetic fixtures |
| `src/chessvision/specialist` | Single-theme dataset tools and template matching |
| `src/chessvision/live` | Live recognition, temporal filter, window and offline replay |
| `src/chessvision/tracking` | Legal move search, FEN, history, sessions, PGN and the tracking pages |
| `src/chessvision/engine` | Stockfish process, asynchronous analysis, cache, engine pages and benchmarks |
| `docs` | 122 lessons and phase reports in Turkish |

## Tests

```powershell
& $py -m pytest
& $py -m pytest --cov=chessvision --cov-report=term-missing
& $py -m ruff check .
& $py -m ruff format --check .
```

Result of the 0.11.1 release audit on 31 December 2026, from a clean clone on Windows 11 with an RTX 4050 laptop:

| Check | Result |
|---|---|
| Automated tests | 697 passed, including 9 with the real Stockfish 19 |
| Skipped | 1, the opt-in physical screen test |
| Coverage | 98% |
| Ruff lint and format, `pip check` | Clean |

Tests need no display, GPU, dataset or checkpoint. GPU tests are skipped without CUDA, real engine tests without an installed Stockfish, and the single physical screen test runs only with `CHESSVISION_ALLOW_CAPTURE=1`.

## Limitations

- No real board was read without error. The real test covers one position, one orientation and few designs.
- The model generalizes poorly to new piece designs and invents pieces on some textured boards.
- The real reference labels were reviewed visually by an AI assistant and not yet confirmed independently.
- The detector missed 3 of 15 tightly cropped screenshots.
- Validation and test data are synthetic, perfectly aligned and saturated.
- Only one training seed was used.
- Small localization errors visibly shift the extracted squares, especially on small boards.
- Rotated, partly hidden and photographed physical boards are not supported.
- Live recognition supports one board theme and was not measured on a physical screen yet. Its trained model is not in this repository, so a new clone must collect data and train first. Engine analysis of a FEN or PGN works without a model.
- A piece held still in the middle of a square looks like a placed piece.
- Tracking was tried on a physical screen in one manual demonstration, which is not an accuracy measurement. Three or more missed half-moves usually need a PGN, a FEN or a restart from the visible board.
- Engine analysis was not tried together with a physical screen. Timed searches with several threads do not repeat exactly.
- A FEN alone has no earlier moves, so repetitions can be missed. Only standard chess is supported.

## Roadmap

| Phase | Work | State |
|---|---|---|
| 1–7 | Capture, detection, grid, dataset, augmentation, CNN, training | Done |
| 8.1 | Reserved synthetic test split | Done |
| 8.2 | Unseen piece styles and themes | Done |
| 8.3 | Real screenshots | Done |
| 8.4.1 | Single-theme specialist dataset tools | Done, dataset collected locally |
| 8.4.2 | Specialist model training and comparison | Done, one theme only |
| 8.4 (general) | More original piece designs and textures, several seeds | Proposed |
| 9 | Live recognition | Implemented (0.9.0), tried by hand |
| 10 | Game tracking, legal moves and FEN | Implemented (0.10.0), one manual demonstration |
| 11 | Stockfish analysis | Implemented (0.11.0, badge fix 0.11.1), test with a physical screen pending |
| 12 | Visual explanations | Planned |
| 13–15 | Automation in permitted training environments, AI coach, packaging | Planned |

## Author

Developed by [kaanarda-dev](https://github.com/kaanarda-dev), computer engineering student. AI coding assistance (Claude Code) was used during development.

## License

No license has been selected, so all rights are reserved. Dependencies keep their own licenses. The `chess` library is GPL-3.0-or-later, which matters for any future distribution. Stockfish is a separate GPL-3.0 program that the user installs locally. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
