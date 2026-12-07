"""Run the built Baspana website on this computer, without external services."""
import argparse
import os
from pathlib import Path
import threading
import webbrowser
import time

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '2')

import uvicorn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise SystemExit("Port must be in 1024..65535")
    os.environ["BASPANA_PORT"] = str(args.port)
    root = Path(__file__).resolve().parent
    if not (root / "frontend/dist/index.html").exists():
        raise SystemExit("Frontend build missing. Run npm install and npm run build inside frontend first.")
    server = uvicorn.Server(uvicorn.Config("server:app", host="127.0.0.1", port=args.port, access_log=False))
    # run.py and server.py live together; imports resolve without changing cwd.
    if not args.no_browser:
        def open_when_ready():
            url = f"http://127.0.0.1:{args.port}"
            for _ in range(90):
                if server.started:
                    webbrowser.open(url)
                    return
                if server.should_exit:
                    return
                time.sleep(0.5)
        threading.Thread(target=open_when_ready, daemon=True).start()
    server.run()
