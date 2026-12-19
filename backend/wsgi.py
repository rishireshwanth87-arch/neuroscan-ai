"""WSGI entrypoint for production Flask serving (gunicorn)."""

from src.app import create_app

app = create_app()
