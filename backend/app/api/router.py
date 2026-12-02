from fastapi import APIRouter

from app.api.routes import documents, query, system

api_router = APIRouter(prefix="/api/v1")
for module in (documents, query, system):
    api_router.include_router(module.router)
