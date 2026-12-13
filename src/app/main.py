from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.observability import metrics_middleware, metrics_response

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0")
app.include_router(router)
app.middleware("http")(metrics_middleware)
app.add_api_route("/metrics", metrics_response, methods=["GET"], include_in_schema=False)
