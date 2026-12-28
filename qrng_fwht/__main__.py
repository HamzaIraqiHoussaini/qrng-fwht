"""Allow invoking the CLI via `python -m qrng_fwht`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
