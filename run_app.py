"""Start Streamlit after initializing the native OCR binding on the main thread.

The Windows tesserocr wheel initializes cysignals, which must run before
Streamlit's script thread starts. This also makes cold starts deterministic.
"""
import os
from pathlib import Path
import sys


def main() -> None:
    import tesserocr  # noqa: F401 -- required initialization on the main thread
    from streamlit.web import cli

    root = Path(__file__).resolve().parent
    os.chdir(root)
    sys.argv = ["streamlit", "run", str(root / "app.py"), "--server.address=127.0.0.1", "--server.port=8502", *sys.argv[1:]]
    raise SystemExit(cli.main())


if __name__ == "__main__":
    main()
