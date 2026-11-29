"""The default CORS allowlist covers both local dev origins.

Playwright, `pnpm wait-ready` and the verify docs drive the web app at
http://127.0.0.1:3000, while a person usually opens http://localhost:3000.
The browser treats those as different origins, so the API must allow both
or every API call from the 127.0.0.1 tab fails with "Can't reach the API".
"""


def test_default_cors_origins_allow_localhost_and_loopback_ip(monkeypatch):
    from app.config.settings import Settings

    monkeypatch.delenv("API_CORS_ORIGINS", raising=False)
    origins = Settings(_env_file=None).cors_origins
    assert "http://localhost:3000" in origins
    assert "http://127.0.0.1:3000" in origins
