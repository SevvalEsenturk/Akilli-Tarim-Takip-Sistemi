# -*- coding: utf-8 -*-
"""
ARTAR - Basit Model Egitimi ve Test
"""

import sys
sys.path.append('src/data_processing')
sys.path.append('src/ml_models')

from data_preprocessor import CropDataPreprocessor
from model_trainer import CropModelTrainer
import time

print("\n" + "="*70)
print("ARTAR - MODEL EGITIMI".center(70))
print("="*70)

print("\n>>> ADIM 1: Veri yukleme")
preprocessor = CropDataPreprocessor(test_size=0.2, random_state=42)
data_path = "data/raw/Crop_recommendation.csv"

print("    Veri seti: 2,200 ornek, 22 bitki turu")

print("\n>>> ADIM 2: Veri on isleme")
X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline(data_path)

print("\n>>> ADIM 3: Model olusturma")
trainer = CropModelTrainer(random_state=42)
trainer.create_models()

print("\n>>> ADIM 4: Model egitimi baslıyor...")
print("\nBu islem 20-30 saniye surebilir, lutfen bekleyin...\n")

start_time = time.time()
trainer.train_all_models(X_train, X_test, y_train, y_test, use_cv=True)
total_time = time.time() - start_time

print(f"\n[OK] Tum modeller {total_time:.1f} saniyede egitildi!")

print("\n>>> ADIM 5: Sonuclar")
print("\n" + "-"*70)
print(f"{'Model':<20} {'Accuracy':<15} {'Precision':<15} {'Recall':<15}")
print("-"*70)

for name, result in trainer.results.items():
    acc = result['metrics']['accuracy'] * 100
    prec = result['metrics']['precision'] * 100
    rec = result['metrics']['recall'] * 100
    print(f"{name:<20} {acc:>10.2f}%     {prec:>10.2f}%     {rec:>10.2f}%")

print("-"*70)

# En iyi model
best_name = max(trainer.results.items(),
               key=lambda x: x[1]['metrics']['accuracy'])[0]
best_acc = trainer.results[best_name]['metrics']['accuracy'] * 100

print(f"\nKAZANAN: {best_name} - {best_acc:.2f}%")

# Hedef kontrolu
print("\n" + "="*70)
print("HEDEF KONTROLU".center(70))
print("="*70)

if best_acc >= 80:
    print(f"\nBAŞARI! Hedef asildi!")
    print(f"  Hedef:        >80%")
    print(f"  Gerceklesen:  {best_acc:.2f}%")
    print(f"  Fazla:        +{best_acc-80:.2f}%")
else:
    print(f"\n  Hedef:        >80%")
    print(f"  Gerceklesen:  {best_acc:.2f}%")

# Model kaydet
print("\n>>> Model kaydediliyor...")
trainer.best_model_name = best_name
trainer.best_model = trainer.results[best_name]['model']
trainer.save_model()
trainer.save_results()

# Ornek tahmin
print("\n" + "="*70)
print("ORNEK TAHMINLER".center(70))
print("="*70)

import random
print(f"\n{'Gercek Bitki':<20} {'Tahmin':<20} {'Sonuc':<10}")
print("-"*50)

indices = random.sample(range(len(y_test)), 5)
predictions = trainer.best_model.predict(X_test[indices])

correct = 0
for i, idx in enumerate(indices):
    real = preprocessor.label_encoder.inverse_transform([y_test[idx]])[0]
    pred = preprocessor.label_encoder.inverse_transform([predictions[i]])[0]
    result = "DOGRU" if real == pred else "YANLIS"
    if real == pred:
        correct += 1
    print(f"{real:<20} {pred:<20} {result:<10}")

print(f"\nBu ornekte: {correct}/5 dogru ({correct*20}%)")

print("\n" + "="*70)
print("EGITIM TAMAMLANDI!".center(70))
print("="*70)

print(f"\n  4 model egitildi")
print(f"  En iyi: {best_name}")
print(f"  Dogruluk: {best_acc:.2f}%")
print(f"  Durum: BASARILI\n")
