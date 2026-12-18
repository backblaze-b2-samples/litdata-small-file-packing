from typing import Literal

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Typed JSON body for unhandled server errors (HTTP 500).

    The shape mirrors FastAPI's `HTTPException` default (`{"detail": ...}`)
    so the frontend api-client can read `.detail` uniformly for every error
    status, whether the failure was a deliberate `HTTPException` or an
    uncaught exception converted to a 500 by the catch-all middleware.
    """

    detail: str = "Internal server error"


class StorageAccessDeniedDetail(BaseModel):
    code: Literal["storage_access_denied"]
    message: str
    prefix: str
    selected_count: int = Field(ge=0, description="Items selected before storage refused the operation.")


class StorageAccessDeniedResponse(BaseModel):
    detail: StorageAccessDeniedDetail


class StorageAccessDenied(RuntimeError):
    """Storage denied access to an application-supplied key prefix."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        super().__init__(prefix)

    def __str__(self) -> str:
        scope = repr(self.prefix) if self.prefix else "the bucket root"
        return f"B2 access denied for {scope}. Check application key permissions in docs/setup-b2.md."

    def detail(self, selected_count: int) -> StorageAccessDeniedDetail:
        return StorageAccessDeniedDetail(
            code="storage_access_denied", message=str(self), prefix=self.prefix, selected_count=selected_count,
        )
