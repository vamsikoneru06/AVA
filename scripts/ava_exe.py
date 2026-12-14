"""Entry point for the standalone executable (PyInstaller): built with PyInstaller, see README "Building"."""
import sys

from ava.cli import main

if __name__ == "__main__":
    sys.exit(main())
