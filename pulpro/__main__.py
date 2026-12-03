"""Arranque: ``python -m pulpro [fichero.mcm | proyecto.pulpro] [--demo]``."""
import sys

from pulpro.gui.main_window import main

if __name__ == "__main__":
    sys.exit(main())
