# -*- coding: utf-8 -*-
"""
API Test Scripti
"""

import requests
import json

API_URL = "http://localhost:8000"

print("="*70)
print("ARTAR API TEST".center(70))
print("="*70)

# 1. Health Check
print("\n>>> Test 1: Health Check")
response = requests.get(f"{API_URL}/health")
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2))

# 2. Model Info
print("\n>>> Test 2: Model Bilgileri")
response = requests.get(f"{API_URL}/model-info")
print(json.dumps(response.json(), indent=2))

# 3. Tum Bitkiler
print("\n>>> Test 3: Desteklenen Bitkiler")
response = requests.get(f"{API_URL}/crops")
data = response.json()
print(f"Toplam: {data['total_crops']} bitki")
print(f"Ilk 10: {', '.join(data['crops'][:10])}")

# 4. Tahmin - Pirinc
print("\n>>> Test 4: Tahmin - Pirinc Kosullari")
payload = {
    "N": 80,
    "P": 50,
    "K": 40,
    "temperature": 24.5,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 240.0
}

response = requests.post(f"{API_URL}/predict", json=payload)
result = response.json()

print(f"\nTahmini Bitki: {result['predicted_crop'].upper()}")
print(f"Guven: {result['confidence']:.2f}%")
print(f"\nTop 3:")
for i, rec in enumerate(result['top_3_recommendations'], 1):
    print(f"  {i}. {rec['crop']:<15} {rec['confidence']:>6.2f}%")

# 5. Tahmin - Nohut
print("\n>>> Test 5: Tahmin - Nohut Kosullari")
payload = {
    "N": 40,
    "P": 60,
    "K": 80,
    "temperature": 20.0,
    "humidity": 17.0,
    "ph": 7.0,
    "rainfall": 65.0
}

response = requests.post(f"{API_URL}/predict", json=payload)
result = response.json()

print(f"\nTahmini Bitki: {result['predicted_crop'].upper()}")
print(f"Guven: {result['confidence']:.2f}%")

# 6. Batch Predict
print("\n>>> Test 6: Toplu Tahmin (3 ornek)")
batch_payload = [
    {"N": 80, "P": 50, "K": 40, "temperature": 24, "humidity": 82, "ph": 6.5, "rainfall": 240},
    {"N": 40, "P": 60, "K": 80, "temperature": 20, "humidity": 17, "ph": 7.0, "rainfall": 65},
    {"N": 100, "P": 75, "K": 50, "temperature": 27, "humidity": 80, "ph": 5.5, "rainfall": 100}
]

response = requests.post(f"{API_URL}/batch-predict", json=batch_payload)
result = response.json()

print(f"\nToplam Tahmin: {result['total_predictions']}")
for i, pred in enumerate(result['predictions'], 1):
    print(f"  {i}. {pred['predicted_crop']:<15} ({pred['confidence']:.1f}%)")

print("\n" + "="*70)
print("TUM TESTLER TAMAMLANDI!".center(70))
print("="*70)

print(f"\nAPI Dokümantasyonu: {API_URL}/docs")
print(f"ReDoc: {API_URL}/redoc")
