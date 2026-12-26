class GatewayError(Exception):
    """An expected failure. Carries only a code, so logging or persisting it cannot leak input."""

    def __init__(self, code: str, http_status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.http_status = http_status


class ProviderError(GatewayError):
    def __init__(self, code: str) -> None:
        super().__init__(code, 503)
