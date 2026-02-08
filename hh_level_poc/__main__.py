"""Module entrypoint.

Usage:
    python -m hh_level_poc --csv path/to/hh.csv --out output_dir
"""

from .cli import main

if __name__ == "__main__":
    main()
