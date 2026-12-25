#!/usr/bin/env python3
"""Entry point for Lotus AI Studio desktop application.

Launch:
    .venv/bin/python -m desktop.main
"""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from desktop.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName('Lotus AI Studio')
    app.setOrganizationName('Nelumbo Nucifera Project')
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
