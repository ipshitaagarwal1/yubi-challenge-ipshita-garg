"""``uvicorn voiceguard.api.main:app`` (the semantic model is trained at start-up)."""

from voiceguard.api.app import create_app

app = create_app()
