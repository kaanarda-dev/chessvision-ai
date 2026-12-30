"""Native input windows. Each one opens only after a key press of the user."""

import subprocess
import sys
from pathlib import Path


class Dialogs:
    def _ask(self, function):
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            return function(root)
        finally:
            root.destroy()

    def file(self, title: str, kinds: list[tuple[str, str]], folder: Path | None):
        from tkinter import filedialog

        start = str(folder) if folder and folder.is_dir() else None
        name = self._ask(
            lambda root: filedialog.askopenfilename(
                parent=root, title=title, filetypes=kinds, initialdir=start
            )
        )
        return Path(name) if name else None

    def text(self, title: str, prompt: str, initial="") -> str | None:
        from tkinter import simpledialog

        return self._ask(
            lambda root: simpledialog.askstring(
                title, prompt + " " * 60, initialvalue=initial, parent=root
            )
        )

    def number(self, title: str, prompt: str, low: int, high: int) -> int | None:
        from tkinter import simpledialog

        return self._ask(
            lambda root: simpledialog.askinteger(
                title, prompt, minvalue=low, maxvalue=high, parent=root
            )
        )

    def copy(self, text: str) -> bool:
        """Clipboard copy of an ASCII FEN through the Windows clip command."""
        if sys.platform != "win32":
            return False
        done = subprocess.run(["clip"], input=text.encode("ascii"), check=False)
        return done.returncode == 0
