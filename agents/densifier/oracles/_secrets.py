"""Secret Manager helpers — shared by all oracle adapters.

Caches resolved secrets in-process so we don't re-hit Secret Manager per call.
"""
from __future__ import annotations

import functools
import os

PROJECT_ID = os.environ.get("GCP_PROJECT", "${GCP_PROJECT}")


@functools.lru_cache(maxsize=16)
def get_secret(name: str, version: str = "latest") -> str:
    """Fetch a secret from Secret Manager. Env var override via `NEGENTROPIC_<NAME>`.

    Lazy-imports google-cloud-secret-manager so unit tests don't require it.
    """
    env_override = os.environ.get(f"NEGENTROPIC_{name.upper().replace('-', '_')}")
    if env_override:
        return env_override
    from google.cloud import secretmanager  # type: ignore
    client = secretmanager.SecretManagerServiceClient()
    path = f"projects/{PROJECT_ID}/secrets/{name}/versions/{version}"
    response = client.access_secret_version(request={"name": path})
    return response.payload.data.decode("utf-8").strip()
