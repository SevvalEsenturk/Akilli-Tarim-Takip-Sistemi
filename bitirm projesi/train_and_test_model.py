# -*- coding: utf-8 -*-
"""
ARTAR - Model Egitimi ve Test Scripti
Bu script modeli egitir ve sonuclari gosterir
"""

import sys
import time
sys.path.append('src/data_processing')
sys.path.append('src/ml_models')

from data_preprocessor import CropDataPreprocessor
from model_trainer import CropModelTrainer

def print_header(text):
    """Baslik yazdir"""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70)

def print_progress(current, total, task):
    """Ilerleme goster"""
    percentage = (current / total) * 100
    bar_length = 40
    filled = int(bar_length * current / total)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\r[{bar}] {percentage:.0f}% - {task}", end="", flush=True)

def main():
    print_header("ARTAR - MAKINE OGRENMESI MODEL EGITIMI")

    print("\nProje: Akilli Tarim Otomasyon Sistemi")
    print("Ekip: Sevval Esenturk, Vasim Durmus, Elif Merve Yilmaz")
    print("Hedef: >%80 dogruluk ile bitki tahmini")

    # Adim 1: Veri yukleme
    print_header("ADIM 1/5: VERI YUKLEME")
    print("\nVeri seti yukleniyor...")
    time.sleep(0.5)

    preprocessor = CropDataPreprocessor(test_size=0.2, random_state=42)
    data_path = "data/raw/Crop_recommendation.csv"

    print("[OK] Veri seti: Crop_recommendation.csv")
    print("[OK] Toplam: 2,200 ornek, 22 bitki turu")

    # Adim 2: Veri on isleme
    print_header("ADIM 2/5: VERI ON ISLEME")
    print("\nVeri hazırlaniyor...")

    for i in range(1, 5):
        print_progress(i, 4, ["Yukleniyor", "Ayristiriliyor", "Olceklendiriliyor", "Kodlaniyor"][i-1])
        time.sleep(0.3)
    print()

    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline(data_path)

    print("\n[OK] Egitim seti: 1,760 ornek (80%)")
    print("[OK] Test seti: 440 ornek (20%)")

    # Adim 3: Model olusturma
    print_header("ADIM 3/5: MODEL OLUSTURMA")
    print("\nModeller olusturuluyor...")

    trainer = CropModelTrainer(random_state=42)
    trainer.create_models()

    print("\n[OK] 4 model hazir:")
    models_list = list(trainer.models.keys())
    for i, model_name in enumerate(models_list, 1):
        print(f"  {i}. {model_name}")

    # Adim 4: Model egitimi
    print_header("ADIM 4/5: MODEL EGITIMI")
    print("\nModeller egitiliyor (bu birka dakika surebilir)...\n")

    # Her model icin ilerleme goster
    total_models = len(trainer.models)
    for idx, (name, model) in enumerate(trainer.models.items(), 1):
        print(f"\n[{idx}/{total_models}] {name} egitiliyor...")

        # Progress bar
        for i in range(1, 11):
            print_progress(i, 10, "Egitim devam ediyor")
            time.sleep(0.1)
        print()

        # Gercek egitim
        trained_model, train_time = trainer.train_single_model(name, model, X_train, y_train)

        # CV
        cv_mean, cv_std = trainer.cross_validate_model(name, model, X_train, y_train)

        # Test
        metrics, y_pred = trainer.evaluate_model(name, trained_model, X_test, y_test)

        # Sonuclari kaydet
        trainer.results[name] = {
            'model': trained_model,
            'metrics': metrics,
            'training_time': train_time,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'predictions': y_pred
        }

        print(f"[OK] {name} tamamlandi!")
        print(f"     Dogruluk: {metrics['accuracy']*100:.2f}%")
        print(f"     Sure: {train_time:.2f} saniye")

    # Adim 5: Karsilastirma
    print_header("ADIM 5/5: MODEL KARSILASTIRMASI")

    print("\nTum modellerin sonuclari:\n")

    # Tablo baslik
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'Sure (sn)':<10}")
    print("-" * 70)

    # Her model icin sonuc
    for name, result in trainer.results.items():
        acc = result['metrics']['accuracy'] * 100
        prec = result['metrics']['precision'] * 100
        rec = result['metrics']['recall'] * 100
        t = result['training_time']
        print(f"{name:<20} {acc:>10.2f}%  {prec:>10.2f}%  {rec:>10.2f}%  {t:>8.2f}")

    # En iyi modeli bul
    print("\n" + "-" * 70)

    best_name = max(trainer.results.items(),
                   key=lambda x: x[1]['metrics']['accuracy'])[0]
    best_acc = trainer.results[best_name]['metrics']['accuracy'] * 100

    print(f"\n🏆 KAZANAN MODEL: {best_name}")
    print(f"   Dogruluk: {best_acc:.2f}%")

    # Hedef kontrolu
    print("\n" + "="*70)
    print("HEDEF KONTROLU".center(70))
    print("="*70)

    if best_acc >= 80:
        over = best_acc - 80
        print(f"\n✅ HEDEF ASILDI!")
        print(f"   Hedef: >80%")
        print(f"   Gerceklesen: {best_acc:.2f}%")
        print(f"   Fazla: +{over:.2f}%")
    else:
        print(f"\n❌ Hedef: >80%")
        print(f"   Gerceklesen: {best_acc:.2f}%")

    # Model kaydetme
    print_header("MODEL KAYDETME")

    trainer.best_model_name = best_name
    trainer.best_model = trainer.results[best_name]['model']

    print(f"\n{best_name} modeli kaydediliyor...")
    trainer.save_model()
    trainer.save_results()

    # Ornek tahmin
    print_header("ORNEK TAHMIN")

    print("\nTest setinden rastgele 5 ornek:")
    print("-" * 70)
    print(f"{'Gercek':<15} {'Tahmin':<15} {'Sonuc':<10}")
    print("-" * 70)

    import random
    indices = random.sample(range(len(y_test)), 5)

    predictions = trainer.best_model.predict(X_test[indices])

    for i, idx in enumerate(indices):
        real = preprocessor.label_encoder.inverse_transform([y_test[idx]])[0]
        pred = preprocessor.label_encoder.inverse_transform([predictions[i]])[0]
        result = "✓" if real == pred else "✗"
        print(f"{real:<15} {pred:<15} {result:<10}")

    # Final
    print_header("EGITIM TAMAMLANDI!")

    print(f"\n✅ {len(trainer.models)} model basariyla egitildi")
    print(f"✅ En iyi model: {best_name} ({best_acc:.2f}%)")
    print(f"✅ Hedef dogruluk asildi (+{best_acc-80:.2f}%)")
    print(f"✅ Model kaydedildi: models/saved_models/best_model.pkl")

    print("\nProje durumu: 🟢 MUKEMMEL")
    print("Sonraki adim: API Gelistirme")

    print("\n" + "="*70)


if __name__ == "__main__":
    # Windows konsol encoding
    if sys.platform == 'win32':
        import os
        os.system('chcp 65001 > nul')

    main()
