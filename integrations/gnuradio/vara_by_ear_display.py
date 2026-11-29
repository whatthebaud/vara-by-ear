"""GNU Radio display for vara-by-ear: a table of decoded frames for a QT GUI flowgraph.

Connect its `frames` input to the decoder block's `frames` output. Each decoded
event becomes a row: when, what kind of frame, how well it was received, and
what it says. Works with PyQt5 (GNU Radio 3.10) and PyQt6 (the development branch).
"""
import os
import re
import sys

import pmt
from gnuradio import gr

# Use whichever Qt the flowgraph has already loaded: mixing the two does not work.
if "PyQt5" in sys.modules and "PyQt6" not in sys.modules:
    from PyQt5 import QtCore, QtGui, QtWidgets
elif "PyQt6" in sys.modules:
    from PyQt6 import QtCore, QtGui, QtWidgets
else:
    try:
        from PyQt6 import QtCore, QtGui, QtWidgets
    except ImportError:
        from PyQt5 import QtCore, QtGui, QtWidgets

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

BACK, PANEL, INK, MUTED, RULE = "#17171a", "#222226", "#ffffff", "#b9b9c3", "#3a3a41"
KINDS = {"data": ("■ data", "#ffb000"), "callsign": ("★ callsign", "#ffe66d"), "control": ("◆ control", "#ff5d8f"),
         "morse": ("♪ Morse ID", "#b388ff"), "tuning": ("♪ tone", "#b388ff"), "seeds": ("✓ seeds", "#3ddc97"),
         "behind": ("! behind", "#ff6b6b")}
_ANSI = re.compile(r"\033\[[0-9;]*m")


def _cells(event):
    """(kind label, kind color, received, received color, contents) for one event from the decoder."""
    import vara_turbo_decode as decoder
    kind, first = event.get("kind", ""), str(event.get("text", "")).split("\n")[0]
    label, shade = KINDS.get(kind, (kind, MUTED))
    if kind not in ("data", "callsign", "control", "morse", "tuning"):
        return label, shade, "", MUTED, first
    name, reception, says, small = (_ANSI.sub("", part) for part in decoder._row(kind, re.sub(r"  \[[^\]]+\]", "", first)))
    if kind == "data":
        label = name
    got = re.match(r"\s*(\d+)/(\d+)", reception)
    part = int(got.group(1)) / int(got.group(2)) if got else 0.0
    color = "#3ddc97" if part >= 0.9 else "#ffe66d" if part >= 0.75 else "#ff6b6b"
    return label, shade, got.group(0).strip() if got else "", color, says + (f"   {small}" if small else "")


class vara_display(gr.sync_block, QtWidgets.QFrame):
    """A table of decoded VARA HF frames."""

    arrived = QtCore.pyqtSignal(object)

    def __init__(self, title="VARA HF, decoded", rows=500, parent=None):
        gr.sync_block.__init__(self, name="VARA HF Display", in_sig=None, out_sig=None)
        QtWidgets.QFrame.__init__(self, parent)
        self.rows = int(rows)
        self.heading = QtWidgets.QLabel(title)
        self.count = QtWidgets.QLabel("waiting for frames")
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["time", "kind", "received", "contents"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setStretchLastSection(True)
        header.setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        for column, width in enumerate((92, 150, 96)):
            self.table.setColumnWidth(column, width)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.heading)
        top.addStretch(1)
        top.addWidget(self.count)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(12, 10, 12, 12)
        box.addLayout(top)
        box.addWidget(self.table)
        self.setMinimumHeight(220)
        self.setStyleSheet(f"""
            QFrame {{ background: {BACK}; }}
            QLabel {{ color: {INK}; font-size: 15px; font-weight: 600; }}
            QTableWidget {{ background: {PANEL}; color: {INK}; border: 1px solid {RULE}; border-radius: 6px;
                            font-family: 'DejaVu Sans Mono', monospace; font-size: 13px; }}
            QTableWidget::item {{ padding: 4px 8px; border: none; }}
            QTableWidget::item:selected {{ background: {RULE}; }}
            QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {RULE};
                                    padding: 6px 8px; font-size: 12px; }}
        """)
        self.count.setStyleSheet(f"color: {MUTED}; font-size: 12px; font-weight: 400;")
        self.totals = {}
        self.arrived.connect(self.add)                       # messages come in on GNU Radio's thread; rows are added on Qt's
        self.message_port_register_in(pmt.intern("frames"))
        self.set_msg_handler(pmt.intern("frames"), self.handle)

    def handle(self, message):
        try:
            self.arrived.emit(pmt.to_python(message))
        except Exception:
            pass

    def add(self, event):
        if not isinstance(event, dict):
            return
        label, shade, received, color, contents = _cells(event)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, (text, tint, bold) in enumerate(((event.get("clock", ""), MUTED, False), (label, shade, True),
                                                      (received, color, False), (contents, INK, False))):
            item = QtWidgets.QTableWidgetItem(str(text))
            item.setForeground(QtGui.QBrush(QtGui.QColor(tint)))
            if bold:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.table.setItem(row, column, item)
        while self.table.rowCount() > self.rows:
            self.table.removeRow(0)
        self.table.scrollToBottom()
        kind = event.get("kind", "")
        if kind in ("data", "callsign", "control"):
            self.totals[kind] = self.totals.get(kind, 0) + 1
            self.count.setText("   ".join(f"{n} {k}" for k, n in self.totals.items()))

    def work(self, input_items, output_items):
        return 0
