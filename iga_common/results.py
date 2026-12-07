"""Read and write scalar results from adaptive runs."""

import csv

def read_history(path, *, encoding="utf-8"):
    """Read a CSV result table."""
    with path.open(encoding=encoding, newline="") as stream:
        return list(csv.DictReader(stream))

def write_table(path, rows):
    """Write a CSV result table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
