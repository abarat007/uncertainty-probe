"""Text rule shared by the error audit and the demo site."""

import re

NUM = re.compile(r"^\s*[\(\$£€+\-−–]*\s*[\d.]*\d")


def is_numeric(choices) -> bool:
    """At least three of the four options start with a number (after an optional $, sign or bracket)."""
    return sum(bool(NUM.match(str(c))) for c in choices) >= 3
