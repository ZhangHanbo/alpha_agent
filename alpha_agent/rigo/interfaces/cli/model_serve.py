"""Start a loopback service for one or more trainable vision-language checkpoints."""

import os
from pathlib import Path


def register(commands):
    parser = commands.add_parser("model-serve", help="Serve vision-language model proposals over local HTTP")
    parser.add_argument("--config", type=Path, required=True)
    parser.set_defaults(handler=run)


def run(args):
    import uvicorn

    from ..transports.model.server import create_model_app, load_model_server_config

    config = load_model_server_config(args.config)
    token = os.environ.get(config.token_env)
    if not token:
        raise ValueError(f"Set {config.token_env} before starting model-serve")
    app = create_model_app(config, token=token)
    uvicorn.run(app, host="127.0.0.1", port=config.port, proxy_headers=False, access_log=False)
    return 0
