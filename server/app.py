"""FastAPI application for the DispatchR Environment."""

from openenv.core import create_app

from models import DispatchAction, DispatchObservation
from server.openenv_adapter import OpenEnvDispatcher


app = create_app(
    OpenEnvDispatcher,
    DispatchAction,
    DispatchObservation,
    env_name="dispatchr",
    max_concurrent_envs=4,
)


def main(host: str = "0.0.0.0", port: int = 7860):
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    main(port=args.port)
