from .health import router as health_router
from .cases import router as cases_router
from .images import router as images_router
from .auth import router as auth_router

__all__ = ["health_router", "cases_router", "images_router", "auth_router"]
