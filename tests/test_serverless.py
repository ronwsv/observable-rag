"""The Lambda adapter wraps the FastAPI app. Skipped when mangum is absent."""

import pytest

pytest.importorskip("mangum")

from mangum import Mangum  # noqa: E402

from gaprag.api import app  # noqa: E402


def test_mangum_wraps_the_asgi_app():
    handler = Mangum(app)
    assert callable(handler)
