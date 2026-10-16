"""Clean progress pane — the user-facing half of the two-log split.

Driven entirely by structured events (run_events) forwarded from the running
scripts. Shows the current step, a progress bar, live counters
(done / failed / skipped / remaining of N) and a colour-coded list of finished
items. The noisy raw output goes to the separate "Full log" tab instead.
"""
from __future__ import annotations

import os
import subprocess
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QProgressBar,
    QPushButton, QVBoxLayout, QWidget,
)

try:
    import run_events
except Exception:  # pragma: no cover
    run_events = None

_STEP_LABELS = {
    "parse": "Парсинг",
    "download": "Загрузка",
    "transcribe": "Транскрипция",
    "frames": "Кадры",
    "cleanup": "Очистка",
}

# Theme-agnostic status colours (match the greens/oranges already used elsewhere).
_COLOR_DONE = QColor("#4ade80")
_COLOR_FAIL = QColor("#f87171")
_COLOR_SKIP = QColor("#9ca3af")
_COLOR_HEAD = QColor("#93c5fd")


class ProgressPane(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._log_dir: str | None = None
        self._reset_state()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Step header + progress bar
        self.step_label = QLabel("Готов к запуску")
        f = self.step_label.font()
        f.setPointSize(f.pointSize() + 2)
        f.setBold(True)
        self.step_label.setFont(f)
        layout.addWidget(self.step_label)

        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        layout.addWidget(self.bar)

        # Counters line
        self.counters = QLabel("")
        self.counters.setTextFormat(Qt.RichText)
        layout.addWidget(self.counters)

        # Current item line
        self.current = QLabel("")
        self.current.setStyleSheet("color: #888;")
        self.current.setWordWrap(True)
        layout.addWidget(self.current)

        # Finished-items list
        self.list = QListWidget()
        mono = QFont("Menlo, Consolas, monospace")
        mono.setStyleHint(QFont.Monospace)
        self.list.setFont(mono)
        layout.addWidget(self.list, 1)

        # Buttons
        buttons = QHBoxLayout()
        self.clear_btn = QPushButton("Очистить")
        self.copy_btn = QPushButton("Копировать")
        self.open_btn = QPushButton("Открыть папку логов")
        self.clear_btn.clicked.connect(self.reset)
        self.copy_btn.clicked.connect(self._copy_all)
        self.open_btn.clicked.connect(self._open_logs)
        self.open_btn.setEnabled(False)
        buttons.addWidget(self.clear_btn)
        buttons.addWidget(self.copy_btn)
        buttons.addWidget(self.open_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self._refresh_counters()

    # ------------------------------------------------------------------ state

    def _reset_state(self) -> None:
        self._step = ""
        self._total = 0
        self._ok = 0
        self._failed = 0
        self._skipped = 0

    def _done_count(self) -> int:
        return self._ok + self._failed + self._skipped

    # ------------------------------------------------------------------- slots

    def set_log_dir(self, path: str) -> None:
        self._log_dir = path or None
        self.open_btn.setEnabled(bool(self._log_dir))

    def reset(self) -> None:
        self._reset_state()
        self.list.clear()
        self.current.setText("")
        self.step_label.setText("Готов к запуску")
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self._refresh_counters()

    def on_progress(self, evt: dict) -> None:
        kind = evt.get("kind", "")
        if kind == "step":
            self._begin_step(evt.get("step", ""), total=None)
        elif kind == "batch_start":
            self._begin_step(evt.get("step", ""), total=evt.get("total", 0),
                             label=evt.get("label", ""))
        elif kind == "item_start":
            self.current.setText(self._human(evt))
        elif kind == "chunk":
            self.current.setText(self._human(evt))
        elif kind == "item_done":
            self._ok += 1
            self._add_item(evt, _COLOR_DONE)
        elif kind == "item_skip":
            self._skipped += 1
            self._add_item(evt, _COLOR_SKIP)
        elif kind == "item_fail":
            self._failed += 1
            self._add_item(evt, _COLOR_FAIL)
        elif kind == "summary":
            self._ok = evt.get("ok", self._ok)
            self._failed = evt.get("failed", self._failed)
            self._skipped = evt.get("skipped", self._skipped)
            self._total = evt.get("total", self._total)
            self.current.setText("")
            self._add_row(self._human(evt), _COLOR_HEAD, bold=True)
            self._refresh_bar()
            self._refresh_counters()

    # -------------------------------------------------------------- rendering

    @staticmethod
    def _human(evt: dict) -> str:
        if run_events is not None:
            return run_events.render_human(evt)
        return f"{evt.get('kind', '')}: {evt.get('name', '')}".strip()

    def _begin_step(self, step: str, total, label: str = "") -> None:
        self._step = step
        if total is not None:
            # A fresh batch for this step — reset its counters.
            self._total = total
            self._ok = self._failed = self._skipped = 0
            head = f"=== {_STEP_LABELS.get(step, step)}: {total} шт. ==="
            if label:
                head += f" — {label}"
            self._add_row(head, _COLOR_HEAD, bold=True)
        self.step_label.setText(_STEP_LABELS.get(step, step) or "Обработка")
        self.current.setText("")
        self._refresh_bar()
        self._refresh_counters()

    def _add_item(self, evt: dict, color: QColor) -> None:
        self._add_row(self._human(evt), color)
        self._refresh_bar()
        self._refresh_counters()

    def _add_row(self, text: str, color: QColor, *, bold: bool = False) -> None:
        item = QListWidgetItem(text)
        item.setForeground(color)
        if bold:
            fnt = item.font()
            fnt.setBold(True)
            item.setFont(fnt)
        at_bottom = self.list.verticalScrollBar().value() >= (
            self.list.verticalScrollBar().maximum() - 2
        )
        self.list.addItem(item)
        if at_bottom:
            self.list.scrollToBottom()

    def _refresh_bar(self) -> None:
        if self._total > 0:
            self.bar.setRange(0, self._total)
            self.bar.setValue(min(self._done_count(), self._total))
            self.bar.setFormat(f"%v / %m  (%p%)")
        else:
            self.bar.setRange(0, 1)
            self.bar.setValue(0)
            self.bar.setFormat("")

    def _refresh_counters(self) -> None:
        remaining = max(self._total - self._done_count(), 0)
        parts = [
            f"<span style='color:#4ade80'>✓ {self._ok} готово</span>",
            f"<span style='color:#f87171'>✗ {self._failed} ошибки</span>",
            f"<span style='color:#9ca3af'>⏭ {self._skipped} пропущено</span>",
        ]
        tail = f"⏳ {remaining} осталось из {self._total}" if self._total else ""
        html = "&nbsp;&nbsp;&nbsp;".join(parts)
        if tail:
            html += f"&nbsp;&nbsp;&nbsp;{tail}"
        self.counters.setText(html)

    # --------------------------------------------------------------- actions

    def _copy_all(self) -> None:
        from PySide6.QtWidgets import QApplication
        lines = [self.list.item(i).text() for i in range(self.list.count())]
        QApplication.clipboard().setText("\n".join(lines))

    def _open_logs(self) -> None:
        if not self._log_dir or not os.path.isdir(self._log_dir):
            return
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", self._log_dir])
            elif sys.platform.startswith("win"):
                os.startfile(self._log_dir)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", self._log_dir])
        except Exception:
            pass
