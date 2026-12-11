from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers import prediction
from app.services.model_service import ModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the model once when the server starts (tests set their own service)
    if not hasattr(app.state, "model_service"):
        app.state.model_service = ModelService().load()
    yield


app = FastAPI(
    title=settings.API_TITLE,
    description="Predicts the category of a baby product photo with a fine-tuned MobileNetV2 model.",
    version=settings.API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction.router, prefix="/api/v1", tags=["prediction"])


@app.get("/")
async def root():
    return {"message": settings.API_TITLE, "status": "running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
