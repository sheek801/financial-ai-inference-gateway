from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header

from gateway.api import errors
from gateway.api.auth import ApiKeys
from gateway.contracts.http import ChatRequest, ChatResponse, Principal
from gateway.runtime.service import ChatService


def create_app(service: ChatService, keys: ApiKeys) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        service.close()

    app = FastAPI(title="fin-agent-gateway", lifespan=lifespan)
    errors.install(app, service, keys)

    def principal(authorization: Annotated[str | None, Header()] = None) -> Principal:
        return keys.authenticate(authorization)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "release_id": service.release.release_id}

    @app.post(errors.CHAT_PATH)
    def chat(request: ChatRequest, who: Annotated[Principal, Depends(principal)]) -> ChatResponse:
        return service.handle(who, request)

    return app


def create_default_app() -> FastAPI:
    """For `uvicorn gateway.api.app:create_default_app --factory`."""
    from gateway.providers.anthropic import AnthropicProvider, check_config
    from gateway.settings import Settings
    from gateway.tools.fixtures import Bank

    settings, bank = Settings.from_env(), Bank.load()
    service = ChatService(settings, AnthropicProvider(), bank=bank)
    for config in service.release.models.values():
        check_config(config)
    return create_app(service, ApiKeys.from_file(settings.data_dir / "api_keys.json", bank))
