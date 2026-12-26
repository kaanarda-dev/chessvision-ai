"""Low-overhead resource sampling and terminal progress."""

import subprocess
import sys
import threading
from time import perf_counter

import psutil

MIB = 2**20
QUERY = "utilization.gpu,memory.used,power.draw,temperature.gpu"


class GpuSampler:
    """Read one nvidia-smi line per second in a background thread.

    This never touches the training process's CUDA queue. Values describe the
    whole GPU, including other programs.
    """

    def __init__(self, enabled: bool = True):
        self.samples = []
        self.process = None
        if not enabled:
            return
        try:
            self.process = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={QUERY}"]
                + ["--format=csv,noheader,nounits", "-i", "0", "-l", "1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        except OSError:
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            try:
                self.samples.append(tuple(float(v) for v in line.split(",")))
            except ValueError:
                continue

    def take(self) -> dict:
        """Summarize and clear samples collected since the last call."""
        rows, self.samples = self.samples, []
        if not rows:
            return dict(gpu_util_percent=None, gpu_power_w=None, gpu_temp_c=None)
        return dict(
            gpu_util_percent=sum(r[0] for r in rows) / len(rows),
            gpu_power_w=sum(r[2] for r in rows) / len(rows),
            gpu_temp_c=max(r[3] for r in rows),
        )

    def close(self):
        if self.process:
            self.process.terminate()
            self.process.wait(5)
            self.process.stdout.close()
            self.process = None


def process_memory() -> dict:
    """Parent RSS and the private memory of DataLoader workers."""
    parent = psutil.Process()
    rss = private = count = 0
    for child in parent.children(recursive=True):
        try:
            if "python" not in child.name().lower():
                continue
            info = child.memory_info()
        except psutil.Error:
            continue
        count += 1
        rss += info.rss
        private += getattr(info, "private", info.rss)
    own = parent.memory_info()
    return dict(
        parent_rss_mib=own.rss / MIB,
        parent_private_mib=getattr(own, "private", own.rss) / MIB,
        workers_rss_mib=rss / MIB,
        workers_private_mib=private / MIB,
        worker_processes=count,
        system_ram_percent=psutil.virtual_memory().percent,
    )


def clock(seconds: float) -> str:
    minutes, seconds = divmod(int(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"
    )


class Dashboard:
    """Refresh one line on a terminal, print only epoch rows elsewhere."""

    def __init__(self, stream=None, interval: float = 0.5):
        self.stream = stream or sys.stdout
        self.live = bool(getattr(self.stream, "isatty", lambda: False)())
        self.interval = interval
        self.last = 0.0
        self.width = 0

    def write(self, text: str):
        if self.live and self.width:
            self.stream.write("\r" + " " * self.width + "\r")
            self.width = 0
        self.stream.write(text + "\n")
        self.stream.flush()

    def start(self, name, number, total, config, done):
        self.name, self.epochs = f"[{number}/{total}] {name}", config.training.epochs
        self.begin = perf_counter()
        self.done = done
        self.write(
            f"\n{self.name}  artırma={config.data.augmentation}  "
            f"epoch={self.epochs}  batch={config.data.batch_size}"
            + (f"  devam: epoch {done + 1}" if done else "")
        )

    def batch(self, epoch, index, batches, loss, accuracy, speed, best, lr):
        now = perf_counter()
        if not self.live or now - self.last < self.interval:
            return
        self.last = now
        text = (
            f"\r{self.name}  epoch {epoch}/{self.epochs}  batch {index}/{batches}  "
            f"kayıp {loss:.4f}  doğruluk {accuracy:.3f}  lr {lr:.2e}  "
            f"{speed:.0f} g/sn  en iyi F1 {best:.4f}"
        )
        self.stream.write(text.ljust(self.width))
        self.stream.flush()
        self.width = len(text)

    def epoch(self, row, best):
        elapsed = perf_counter() - self.begin
        remaining = elapsed / (row["epoch"] - self.done) * (self.epochs - row["epoch"])
        peak = row["gpu_peak_mib"]
        self.write(
            f"epoch {row['epoch']:>3}/{self.epochs}  "
            f"eğitim {row['train_loss']:.4f} / {row['train_accuracy']:.4f}  "
            f"doğrulama {row['val_loss']:.4f} / {row['val_accuracy']:.4f}  "
            f"F1 {row['val_macro_f1']:.4f}  en iyi {best['val_macro_f1']:.4f} "
            f"(e{best['epoch']})  lr {row['learning_rate']:.2e}  "
            f"{row['train_images_s']:.0f} g/sn  "
            + (f"VRAM {peak:.0f} MiB  " if peak is not None else "")
            + f"geçen {clock(elapsed)}  kalan ~{clock(remaining)}"
        )
