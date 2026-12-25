"""Module entrypoint allowing `python -m weights_gate`."""

from weights_gate.interfaces.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
