"""During a scoring run: are the pictures the server gets showing handles?

Reads the server log (one ``decide`` line per decision, with the picture's mean brightness and
the number of marks). Exits 22 when, among lit pictures (mean > 30; blank knock-outs are dark),
more than half got no mark: the pictures are broken and the run is wasted. Exits 0 otherwise,
or when there are too few decisions to tell.

    python scripts/check_marks.py runs/suite_v5/serve.log
"""

from __future__ import annotations

import re
import sys

LINE = re.compile(r"marks (\d+) \[\d+x\d+ mean (\d+)")


def main(path: str) -> int:
    lit = empty = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        match = LINE.search(line)
        if match and int(match.group(2)) > 30:
            lit += 1
            empty += match.group(1) == "0"
    print(f"lit pictures {lit}, without a mark {empty}", flush=True)
    return 22 if lit >= 100 and empty > lit / 2 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
