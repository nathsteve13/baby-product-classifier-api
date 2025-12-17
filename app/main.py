from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import prediction

app = FastAPI(
    title="MobileNetV2 Prediction API",
    description="API untuk prediksi gambar menggunakan model MobileNetV2",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(prediction.router, prefix="/api/v1", tags=["prediction"])


@app.get("/")
async def root():
    return {"message": "MobileNetV2 Prediction API", "status": "running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
