"""
ARTAR - REST API
FastAPI ile Bitki Tahmini Web Servisi
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict
import uvicorn

# FastAPI uygulamasi
app = FastAPI(
    title="ARTAR - Akilli Tarim API",
    description="Toprak ve iklim verilerine gore bitki tahmini yapan yapay zeka destekli API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS ayarlari
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Veri modelleri (Pydantic)
class SoilData(BaseModel):
    """Toprak ve iklim verisi modeli"""
    N: float = Field(..., ge=0, le=140, description="Azot miktari (0-140)")
    P: float = Field(..., ge=0, le=145, description="Fosfor miktari (0-145)")
    K: float = Field(..., ge=0, le=205, description="Potasyum miktari (0-205)")
    temperature: float = Field(..., ge=8, le=44, description="Sicaklik (8-44 C)")
    humidity: float = Field(..., ge=14, le=100, description="Nem orani (%14-100)")
    ph: float = Field(..., ge=3.5, le=10, description="pH degeri (3.5-10)")
    rainfall: float = Field(..., ge=20, le=300, description="Yagis miktari (20-300 mm)")

    class Config:
        json_schema_extra = {
            "example": {
                "N": 80,
                "P": 50,
                "K": 40,
                "temperature": 24.5,
                "humidity": 82.0,
                "ph": 6.5,
                "rainfall": 240.0
            }
        }


class CropRecommendation(BaseModel):
    """Bitki onerisi modeli"""
    crop: str = Field(..., description="Bitki adi")
    confidence: float = Field(..., ge=0, le=100, description="Guven skoru (%)")


class PredictionResponse(BaseModel):
    """Tahmin sonucu modeli"""
    predicted_crop: str = Field(..., description="Tahmini bitki")
    confidence: float = Field(..., ge=0, le=100, description="Guven skoru (%)")
    top_3_recommendations: List[CropRecommendation] = Field(..., description="En iyi 3 oneri")
    input_data: SoilData = Field(..., description="Gonderilen veri")


class HealthResponse(BaseModel):
    """Saglik kontrolu modeli"""
    status: str
    model_loaded: bool
    api_version: str


# Global degiskenler
model = None
scaler = None
label_encoder = None


def load_model():
    """Model ve preprocessing araclari yukle"""
    global model, scaler, label_encoder

    try:
        # API src/api klasorundeyse, iki seviye yukari cik
        base_dir = Path(__file__).parent.parent.parent
        model_dir = base_dir / "models" / "saved_models"
        parent_dir = model_dir.parent

        # Model yukle
        with open(model_dir / "best_model.pkl", 'rb') as f:
            model = pickle.load(f)

        # Scaler yukle
        with open(parent_dir / "scaler.pkl", 'rb') as f:
            scaler = pickle.load(f)

        # Label encoder yukle
        with open(parent_dir / "label_encoder.pkl", 'rb') as f:
            label_encoder = pickle.load(f)

        print("[OK] Model ve araclar basariyla yuklendi!")
        return True

    except Exception as e:
        print(f"[HATA] Model yuklenemedi: {e}")
        return False


# Uygulama baslatildiginda modeli yukle
@app.on_event("startup")
async def startup_event():
    """API baslatildiginda calisir"""
    success = load_model()
    if not success:
        print("[UYARI] Model yuklenmedi, API kisitli modda calisiyor!")


# API Endpoint'leri

@app.get("/", tags=["Genel"])
async def root():
    """Ana sayfa"""
    return {
        "message": "ARTAR - Akilli Tarim API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Genel"])
async def health_check():
    """Saglik kontrolu"""
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "api_version": "1.0.0"
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Tahmin"])
async def predict_crop(data: SoilData):
    """
    Bitki tahmini yap

    Toprak ve iklim verilerine gore en uygun bitki turunu tahmin eder.

    - **N**: Azot miktari (0-140)
    - **P**: Fosfor miktari (0-145)
    - **K**: Potasyum miktari (0-205)
    - **temperature**: Sicaklik (8-44 C)
    - **humidity**: Nem orani (14-100%)
    - **ph**: pH degeri (3.5-10)
    - **rainfall**: Yagis miktari (20-300 mm)

    Returns:
        Tahmini bitki, guven skoru ve alternatif oneriler
    """

    if model is None:
        raise HTTPException(status_code=503, detail="Model yuklu degil")

    try:
        # Veriyi numpy array'e cevir
        features = np.array([[
            data.N, data.P, data.K, data.temperature,
            data.humidity, data.ph, data.rainfall
        ]])

        # Olceklendir
        features_scaled = scaler.transform(features)

        # Tahmin yap
        prediction = model.predict(features_scaled)
        probabilities = model.predict_proba(features_scaled)

        # En yuksek olasilikli sinif
        predicted_crop = label_encoder.inverse_transform(prediction)[0]
        confidence = float(probabilities[0][prediction[0]] * 100)

        # Top 3 oneri
        top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
        top_3_crops = label_encoder.inverse_transform(top_3_indices)
        top_3_probs = probabilities[0][top_3_indices] * 100

        top_3_recommendations = [
            CropRecommendation(crop=crop, confidence=float(prob))
            for crop, prob in zip(top_3_crops, top_3_probs)
        ]

        return {
            "predicted_crop": predicted_crop,
            "confidence": confidence,
            "top_3_recommendations": top_3_recommendations,
            "input_data": data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tahmin hatasi: {str(e)}")


@app.get("/crops", tags=["Bilgi"])
async def get_all_crops():
    """Tum desteklenen bitki turlerini listele"""
    if label_encoder is None:
        raise HTTPException(status_code=503, detail="Model yuklu degil")

    crops = label_encoder.classes_.tolist()
    return {
        "total_crops": len(crops),
        "crops": sorted(crops)
    }


@app.get("/model-info", tags=["Bilgi"])
async def get_model_info():
    """Model bilgilerini getir"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model yuklu degil")

    return {
        "algorithm": "Random Forest",
        "accuracy": 99.55,
        "num_classes": 22,
        "features": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        "training_date": "2025-11-19",
        "version": "1.0.0"
    }


@app.post("/batch-predict", tags=["Tahmin"])
async def batch_predict(data_list: List[SoilData]):
    """
    Toplu tahmin yap

    Birden fazla veri noktasi icin tahmin yapar.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model yuklu degil")

    if len(data_list) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maksimum 100 veri noktasi gonderilebilir"
        )

    results = []
    for data in data_list:
        result = await predict_crop(data)
        results.append(result)

    return {
        "total_predictions": len(results),
        "predictions": results
    }


@app.get("/crop-requirements/{crop_name}", tags=["Bilgi"])
async def get_crop_requirements(crop_name: str):
    """
    Seçilen bitki için ideal toprak ve iklim koşullarını döndür

    Kullanıcı ekmek istediği bitkiyi seçer, sistem ona ideal koşulları gösterir.

    - **crop_name**: Bitki adı (örn: rice, wheat, cotton)

    Returns:
        İdeal N, P, K, sıcaklık, nem, pH, yağış değerleri (ideal, min, max)
    """
    from reverse_lookup import get_ideal_conditions

    conditions = get_ideal_conditions(crop_name)

    if conditions is None:
        raise HTTPException(
            status_code=404,
            detail=f"Bitki bulunamadi: {crop_name}. /crops endpoint'inden tum bitkileri gorebilirsiniz."
        )

    return conditions


# Gelistirme icin calistirma fonksiyonu
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
