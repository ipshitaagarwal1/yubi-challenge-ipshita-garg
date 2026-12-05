"""HTTP API (FastAPI). ``uvicorn voiceguard.api.app:app``."""

from voiceguard.api.app import create_app

__all__ = ["create_app"]
