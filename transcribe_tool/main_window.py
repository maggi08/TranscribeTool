"""QMainWindow: unified input pane + shared log pane + Preferences menu."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMainWindow, QSplitter, QTabWidget

from . import config
from .run_log_writer import RunLogWriter
from .widgets.log_pane import LogPane
from .widgets.progress_pane import ProgressPane
from .widgets.settings_dialog import SettingsDialog
from .widgets.unified_tab import UnifiedTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TranscribeTool")
        self.resize(960, 780)

        # Two logs: a clean progress view and the full raw stream.
        self.progress_pane = ProgressPane(self)
        self.log = LogPane(self)
        self.logs_tabs = QTabWidget(self)
        self.logs_tabs.addTab(self.progress_pane, "Прогресс")
        self.logs_tabs.addTab(self.log, "Полный лог")

        self._run_log = RunLogWriter()

        self.unified = UnifiedTab(self)
        # Full stream → full-log pane + full.log file
        self.unified.output.connect(self.log.append)
        self.unified.output.connect(self._run_log.on_output)
        # Structured progress → progress pane + progress.log file
        self.unified.progress.connect(self.progress_pane.on_progress)
        self.unified.progress.connect(self._run_log.on_progress)
        self.unified.run_started.connect(self._on_run_started)
        self.unified.finished.connect(self._on_finished)
        self.unified.run_state_changed.connect(self._on_run_state)
        self.unified.backend_label_changed.connect(
            lambda text: self.statusBar().showMessage(text, 4000)
        )

        splitter = QSplitter(Qt.Vertical, self)
        splitter.addWidget(self.unified)
        splitter.addWidget(self.logs_tabs)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        self.setCentralWidget(splitter)

        self._build_menu()
        self._restore_geometry()
        self.statusBar().showMessage("Ready")

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        prefs = QAction("Preferences...", self)
        prefs.setShortcut(QKeySequence("Ctrl+,"))
        prefs.triggered.connect(self._open_settings)
        file_menu.addAction(prefs)
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self)
        if dlg.exec():
            self.statusBar().showMessage(
                "Settings saved. Restart to apply new defaults.", 6000
            )
            self.unified._refresh_backend_label()

    def _on_run_started(self, log_dir: str) -> None:
        self.progress_pane.reset()
        self.progress_pane.set_log_dir(log_dir)
        self._run_log.start(log_dir)
        # Bring the clean progress view forward at the start of a run.
        self.logs_tabs.setCurrentWidget(self.progress_pane)

    def _on_finished(self, code: int) -> None:
        self._run_log.close()
        self.statusBar().showMessage(f"Last run finished (exit {code})", 5000)

    def _on_run_state(self, running: bool) -> None:
        self.statusBar().showMessage("Running..." if running else "Ready")

    # --------------------------------------------------------- geometry

    def _restore_geometry(self) -> None:
        geom = config.get("window_geometry")
        if geom:
            try:
                self.restoreGeometry(QByteArray.fromHex(geom.encode("ascii")))
            except Exception:
                pass

    def closeEvent(self, event) -> None:
        try:
            geom_hex = bytes(self.saveGeometry().toHex()).decode("ascii")
            config.set_value("window_geometry", geom_hex)
        except Exception:
            pass
        super().closeEvent(event)
        # Explicit: when the user closes the window, fully quit the app
        # instead of leaving the dock icon active (default macOS Qt behaviour).
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            app.quit()
