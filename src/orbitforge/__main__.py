"""Start the local factory API and its bundled frontend."""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="OrbitForge Mission Control")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("orbitforge.api:app", host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
