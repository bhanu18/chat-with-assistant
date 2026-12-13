"""Account-scoped review and export requests."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["accounts", "preview", "export", "remove"]
    account: str | None = None
    keys: list[str] | None = None
    limit: int = Field(default=20, ge=1, le=100, strict=True)


def create_router(folder: Path) -> APIRouter:
    router = APIRouter(prefix="/api/finetune")

    @router.post("")
    def review(request: ReviewRequest):
        # Loading the UI and other routers does not require a checkpoint database.
        from scripts.finetune.exporter import Exporter, ReviewError

        try:
            exporter = Exporter(folder, request.limit)
            if request.action == "accounts":
                return exporter.labels()
            return exporter.review(request.account or "", request.action, request.keys)
        except ReviewError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    return router
