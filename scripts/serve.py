"""Run the TransitLens web application on this computer.

Usage:  python scripts/serve.py            then open http://127.0.0.1:8000
Needs:  pip install fastapi uvicorn
The model file results/transitlens_blind_model.joblib must exist (final_blind_evaluation.py
creates it; add_model_reference.py adds the values the explanations use).
"""
from __future__ import annotations

import argparse

import uvicorn

from transitlens.service.app import WEB_DIR, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    data = WEB_DIR / "js" / "data.js"
    if not data.is_file():
        print(f"WARNING: no interface found in {WEB_DIR}")
    elif "TL.api" not in data.read_text(encoding="utf-8"):
        print(f"WARNING: {WEB_DIR} still holds the OLD prototype interface (no API calls). "
              "Replace it with the web/ folder from the integration zip.")
    else:
        print(f"Serving the interface from {WEB_DIR}")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
