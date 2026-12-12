"""QApplication bootstrap."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from . import paths
from .main_window import MainWindow


def main() -> int:
    paths.apply_bundled_bins()  # before the window: its engine label looks for mlx_whisper
    app = QApplication(sys.argv)
    app.setApplicationName("TranscribeTool")
    app.setOrganizationName("TranscribeTool")
    app.setQuitOnLastWindowClosed(True)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
