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


def _body(code: str, fields: list[str] | None = None) -> dict[str, object]:
    return {"error": {"code": code} | ({"fields": fields} if fields else {})}


def install(app: FastAPI, service: ChatService, keys: ApiKeys) -> None:
    @app.exception_handler(GatewayError)
    def expected(_: Request, error: GatewayError) -> JSONResponse:
        return JSONResponse(_body(error.code), error.http_status)

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        # Malformed JSON gets here before the auth dependency has run.
        try:
            who = keys.authenticate(request.headers.get("authorization"))
            service.audit_rejection(who, "invalid_request")
        except GatewayError as denied:
            return JSONResponse(_body(denied.code), denied.http_status)
        # A field name can itself be user input, so report only names we know.
        named = {str(part) for e in error.errors() for part in e["loc"]} & set(ChatRequest.model_fields)
        return JSONResponse(_body("invalid_request", sorted(named)), 422)

    @app.exception_handler(HTTPException)
    def http(_: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse(_body(f"http_{error.status_code}"), error.status_code)

    @app.exception_handler(Exception)
    def unexpected(_: Request, error: Exception) -> JSONResponse:
        log.error("unhandled %s", type(error).__name__)
        return JSONResponse(_body("internal_error"), 500)
