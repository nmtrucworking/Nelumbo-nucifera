"""Calm, crisp light industrial design system for Lotus AI Studio.

Inspired by modern precision instruments and native macOS tools:
- Neutral light workspace for readability under lab/factory lighting
- Subtle hairline borders instead of heavy nested boxes
- Single restrained brand accent: Deep Lotus Green (#0F5C4D)
"""
from __future__ import annotations

from pathlib import Path

_ASSETS_DIR = Path(__file__).resolve().parent / 'assets'
_ICON_CHECK = (_ASSETS_DIR / 'check_white.svg').as_posix()
_ICON_CHEVRON_DOWN = (_ASSETS_DIR / 'chevron_down.svg').as_posix()
_ICON_CHEVRON_UP = (_ASSETS_DIR / 'chevron_up.svg').as_posix()

PALETTE = {
    'bg_base': '#F5F6F8',
    'bg_sidebar': '#ECEEF2',
    'bg_card': '#FFFFFF',
    'bg_subtle': '#F0F2F5',
    'border': '#E1E5EB',
    'border_strong': '#CBD2DC',
    'text': '#111827',
    'text_secondary': '#4B5563',
    'text_muted': '#6B7280',
    'accent': '#0F5C4D',
    'accent_hover': '#13725F',
    'accent_soft': '#E6F2EF',
    'info': '#0369A1',
    'warning': '#B45309',
    'danger': '#DC2626',
    'immature': '#2E7D32',
    'mature': '#B45309',
    'overripe': '#374151',
    'recheck': '#0369A1',
}

APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #F5F6F8;
    color: #111827;
    font-family: "SF Pro Text", ".AppleSystemUIFont", "Inter", "Helvetica Neue", "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}

QLabel, QCheckBox {
    background-color: transparent;
}

QScrollArea#CleanScroll {
    background-color: transparent;
    border: none;
}

QScrollArea#CleanScroll > QWidget > QWidget {
    background-color: transparent;
}

QFrame#Sidebar {
    background-color: #ECEEF2;
    border-right: 1px solid #DCDFE6;
}

QFrame#TopBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #E1E5EB;
}

QFrame#Surface, QFrame#Card {
    background-color: #FFFFFF;
    border: 1px solid #E1E5EB;
    border-radius: 10px;
}

QFrame#MetricCard {
    background-color: #FFFFFF;
    border: 1px solid #E1E5EB;
    border-radius: 10px;
}

QFrame#ControlBar {
    background-color: #FFFFFF;
    border: 1px solid #E1E5EB;
    border-radius: 10px;
}

QFrame#ErrorBanner {
    background-color: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 9px;
}

QFrame#InfoBanner {
    background-color: #F0F7F5;
    border: 1px solid #C6E2DB;
    border-radius: 9px;
}

QFrame#WarnBanner {
    background-color: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 9px;
}

QFrame#Divider {
    background-color: #E5E7EB;
    max-height: 1px;
    min-height: 1px;
}

QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #E1E5EB;
    border-radius: 10px;
    margin-top: 10px;
    padding: 18px 14px 12px 14px;
    font-weight: 600;
    font-size: 12px;
    color: #374151;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #374151;
    background-color: #FFFFFF;
}

QLabel#PageTitle {
    font-size: 20px;
    font-weight: 700;
    color: #111827;
}

QLabel#PageSubtitle {
    font-size: 13px;
    color: #6B7280;
}

QLabel#BrandTitle {
    font-size: 15px;
    font-weight: 700;
    color: #111827;
}

QLabel#BrandSub {
    font-size: 11px;
    font-weight: 500;
    color: #6B7280;
}

QLabel#NavSection {
    font-size: 10px;
    font-weight: 700;
    color: #8A93A2;
    letter-spacing: 0.7px;
    padding: 10px 10px 4px 10px;
}

QLabel#SectionLabel {
    font-size: 11px;
    font-weight: 700;
    color: #6B7280;
    letter-spacing: 0.4px;
}

QPushButton#NavButton {
    text-align: left;
    padding: 8px 12px;
    border: 1px solid transparent;
    border-radius: 7px;
    background-color: transparent;
    color: #374151;
    font-weight: 500;
    font-size: 13px;
}

QPushButton#NavButton:hover {
    background-color: #E2E5EB;
    color: #111827;
}

QPushButton#NavButton:checked {
    background-color: #FFFFFF;
    color: #0F5C4D;
    font-weight: 600;
    border: 1px solid #DCDFE6;
}

QPushButton#SegButton {
    padding: 6px 13px;
    border: 1px solid transparent;
    border-radius: 6px;
    background-color: transparent;
    color: #4B5563;
    font-weight: 500;
    font-size: 12px;
}

QPushButton#SegButton:hover {
    color: #111827;
}

QPushButton#SegButton:checked {
    background-color: #FFFFFF;
    color: #0F5C4D;
    font-weight: 600;
    border: 1px solid #D5DAE2;
}

QFrame#SegmentedWrap {
    background-color: #EEF0F4;
    border: 1px solid #E1E5EB;
    border-radius: 8px;
}

QPushButton {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 7px;
    padding: 6px 13px;
    color: #1F2937;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #F3F4F6;
    border-color: #9CA3AF;
}

QPushButton:pressed {
    background-color: #E5E7EB;
}

QPushButton:disabled {
    background-color: #F3F4F6;
    color: #9CA3AF;
    border-color: #E5E7EB;
}

QPushButton#CompactButton {
    padding: 5px 10px;
    font-size: 12px;
    border-radius: 6px;
}

QPushButton#CompactButton:checked {
    background-color: #E6F2EF;
    border-color: #0F5C4D;
    color: #0F5C4D;
    font-weight: 600;
}

QPushButton#PillButton {
    background-color: #F0F2F5;
    border: 1px solid #E1E5EB;
    border-radius: 12px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 500;
    color: #374151;
}

QPushButton#PillButton:hover {
    background-color: #E5E7EB;
    border-color: #CBD2DC;
}

QPushButton#PrimaryButton {
    background-color: #0F5C4D;
    border: 1px solid #0F5C4D;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#PrimaryButton:hover {
    background-color: #13725F;
    border-color: #13725F;
}

QPushButton#PrimaryButton:disabled {
    background-color: #9FBDB6;
    border-color: #9FBDB6;
    color: #FFFFFF;
}

QPushButton#SuccessButton {
    background-color: #0F5C4D;
    border: 1px solid #0F5C4D;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#SuccessButton:hover {
    background-color: #13725F;
}

QPushButton#SuccessButton:disabled {
    background-color: #9FBDB6;
    border-color: #9FBDB6;
    color: #FFFFFF;
}

QPushButton#DangerButton {
    background-color: #FFFFFF;
    border: 1px solid #FCA5A5;
    color: #B91C1C;
    font-weight: 600;
}

QPushButton#DangerButton:hover {
    background-color: #FEF2F2;
    border-color: #EF4444;
}

QPushButton#DangerButton:disabled {
    background-color: #F9FAFB;
    border-color: #E5E7EB;
    color: #9CA3AF;
}

QPushButton#EStopButton {
    background-color: #DC2626;
    border: 1px solid #B91C1C;
    border-radius: 7px;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 12px;
    padding: 6px 14px;
    letter-spacing: 0.3px;
}

QPushButton#EStopButton:hover {
    background-color: #B91C1C;
}

QPushButton#EStopButton:checked {
    background-color: #7F1D1D;
    border: 2px solid #DC2626;
    color: #FFFFFF;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 4px 9px;
    min-height: 24px;
    color: #111827;
    selection-background-color: #D1EAE4;
    selection-color: #111827;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #0F5C4D;
}

QComboBox {
    padding-right: 26px;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid #E5E7EB;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    background-color: #F9FAFB;
}

QComboBox::down-arrow {
    image: url(__ICON_CHEVRON_DOWN__);
    width: 12px;
    height: 12px;
}

QSpinBox, QDoubleSpinBox {
    padding-right: 22px;
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #E5E7EB;
    border-bottom: 1px solid #E5E7EB;
    border-top-right-radius: 6px;
    background-color: #F9FAFB;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 20px;
    border-left: 1px solid #E5E7EB;
    border-bottom-right-radius: 6px;
    background-color: #F9FAFB;
}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url(__ICON_CHEVRON_UP__);
    width: 10px;
    height: 10px;
}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url(__ICON_CHEVRON_DOWN__);
    width: 10px;
    height: 10px;
}

QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    selection-background-color: #E6F2EF;
    selection-color: #0F5C4D;
    color: #111827;
    padding: 3px;
}

QTableWidget, QTableView {
    background-color: #FFFFFF;
    alternate-background-color: #F9FAFB;
    border: 1px solid #E1E5EB;
    border-radius: 8px;
    gridline-color: #F0F2F5;
    color: #1F2937;
}

QTableWidget::item {
    padding: 5px 8px;
}

QTableWidget::item:selected {
    background-color: #E6F2EF;
    color: #0F5C4D;
}

QHeaderView::section {
    background-color: #F9FAFB;
    color: #4B5563;
    font-weight: 600;
    font-size: 11px;
    padding: 7px 8px;
    border: none;
    border-bottom: 1px solid #E1E5EB;
    border-right: 1px solid #F0F2F5;
}

QProgressBar {
    background-color: #EEF0F4;
    border: none;
    border-radius: 3px;
    height: 6px;
}

QProgressBar::chunk {
    border-radius: 3px;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #CBD2DC;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #9CA3AF;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #CBD2DC;
    min-width: 28px;
    border-radius: 4px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

QStatusBar {
    background-color: #FFFFFF;
    border-top: 1px solid #E1E5EB;
    color: #6B7280;
    font-size: 12px;
    padding: 2px 10px;
}

QCheckBox {
    spacing: 8px;
    color: #374151;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1.5px solid #9CA3AF;
    background-color: #FFFFFF;
}

QCheckBox::indicator:checked {
    background-color: #0F5C4D;
    border-color: #0F5C4D;
    image: url(__ICON_CHECK__);
}

QCheckBox::indicator:hover {
    border-color: #0F5C4D;
}

QSplitter::handle {
    background-color: #E5E7EB;
    height: 1px;
}
""".replace('__ICON_CHECK__', _ICON_CHECK).replace('__ICON_CHEVRON_DOWN__', _ICON_CHEVRON_DOWN).replace('__ICON_CHEVRON_UP__', _ICON_CHEVRON_UP)
