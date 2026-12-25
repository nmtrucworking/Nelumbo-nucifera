"""Direction-aware line crossing utilities reusing scripts.lotus_video geometry."""
from __future__ import annotations

from scripts.lotus_video import _point_side_of_line, has_crossed_line

Point = tuple[float, float]
LineSeg = tuple[tuple[int, int], tuple[int, int]]


def crossing_direction(prev_pt: Point, curr_pt: Point, line: LineSeg) -> str | None:
    """Return 'pos', 'neg', or None depending on signed side transition across `line`."""
    if not has_crossed_line(prev_pt, curr_pt, line):
        return None
    s1 = _point_side_of_line(prev_pt, line)
    s2 = _point_side_of_line(curr_pt, line)
    if s1 < 0 <= s2:
        return 'pos'
    if s1 > 0 >= s2:
        return 'neg'
    if s1 == 0 and s2 > 0:
        return 'pos'
    if s1 == 0 and s2 < 0:
        return 'neg'
    return None


def crossed_with_direction(
    prev_pt: Point,
    curr_pt: Point,
    line: LineSeg,
    required_direction: str = 'any',
) -> bool:
    """Return True if motion crosses `line` matching `required_direction` ('any'|'pos'|'neg')."""
    d = crossing_direction(prev_pt, curr_pt, line)
    if d is None:
        return False
    if required_direction == 'any':
        return True
    return d == required_direction
