"""Class definitions, Vietnamese labels, and display colors for Lotus AI Studio."""
from __future__ import annotations

CLASS_ORDER = ('immature', 'mature', 'overripe')
DECISION_ORDER = ('immature', 'mature', 'overripe', 'recheck')

CLASS_ID_TO_NAME = {
    0: 'immature',
    1: 'mature',
    2: 'overripe',
}

CLASS_LABELS_VI = {
    'immature': 'Hạt tươi',
    'mature': 'Hạt già',
    'overripe': 'Hạt đen',
    'recheck': 'Kiểm tra lại',
}

CLASS_TRAY_MAP = {
    'immature': 'Tray A (Tươi)',
    'mature': 'Tray B (Già)',
    'overripe': 'Tray C (Đen)',
    'recheck': 'Tray R (Kiểm tra lại)',
}

CLASS_COLORS_HEX = {
    'immature': '#2E7D32',
    'mature': '#B45309',
    'overripe': '#374151',
    'recheck': '#0369A1',
}

CLASS_COLORS_BGR = {
    'immature': (50, 125, 46),
    'mature': (9, 83, 180),
    'overripe': (81, 65, 55),
    'recheck': (161, 105, 3),
}
