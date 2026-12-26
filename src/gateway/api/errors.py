"""Error responses that never repeat the request. FastAPI's defaults echo rejected input."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from gateway.api.auth import ApiKeys
from gateway.contracts.http import ChatRequest
from gateway.errors import GatewayError
from gateway.runtime.service import ChatService

log = logging.getLogger("gateway.api")
CHAT_PATH = "/v1/chat"


def _body(code: str, fields: list[str] | None = None) -> dict[str, object]:
    return {"error": {"code": code} | ({"fields": fields} if fields else {})}


def install(app: FastAPI, service: ChatService, keys: ApiKeys) -> None:
    def rejected(request: Request) -> JSONResponse | None:
        """Audit a chat request that failed before `handle`. An unreadable body fails before login."""
        try:
            who = keys.authenticate(request.headers.get("authorization"))
        except GatewayError as denied:
            return JSONResponse(_body(denied.code), denied.http_status)
        service.audit_rejection(who, "invalid_request")
        return None

    @app.exception_handler(GatewayError)
    def expected(_: Request, error: GatewayError) -> JSONResponse:
        return JSONResponse(_body(error.code), error.http_status)

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        if denied := rejected(request):
            return denied
        # A field name can itself be user input, so report only names we know.
        named = {str(part) for e in error.errors() for part in e["loc"]} & set(ChatRequest.model_fields)
        return JSONResponse(_body("invalid_request", sorted(named)), 422)

    @app.exception_handler(HTTPException)
    def http(request: Request, error: HTTPException) -> JSONResponse:
        if (request.method, request.url.path) == ("POST", CHAT_PATH) and (denied := rejected(request)):
            return denied
        return JSONResponse(_body(f"http_{error.status_code}"), error.status_code)

    @app.exception_handler(Exception)
    def unexpected(_: Request, error: Exception) -> JSONResponse:
        log.error("unhandled %s", type(error).__name__)
        return JSONResponse(_body("internal_error"), 500)
