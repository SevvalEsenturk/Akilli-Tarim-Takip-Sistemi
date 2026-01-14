# -*- coding: utf-8 -*-
"""
ARTAR - Interaktif Bitki Tahmini
Toprak ve iklim verilerine gore bitki onerisi yapar
"""

import pickle
import numpy as np
from pathlib import Path

class CropPredictor:
    """Bitki tahmin sinifi"""

    def __init__(self, model_dir="models/saved_models"):
        """Model ve preprocessing araclari yukle"""
        self.model_dir = Path(model_dir)

        # Model yukle
        with open(self.model_dir / "best_model.pkl", 'rb') as f:
            self.model = pickle.load(f)

        # Scaler yukle
        with open(self.model_dir.parent / "scaler.pkl", 'rb') as f:
            self.scaler = pickle.load(f)

        # Label encoder yukle
        with open(self.model_dir.parent / "label_encoder.pkl", 'rb') as f:
            self.label_encoder = pickle.load(f)

        print("[OK] Model ve araclari yuklendi!")

    def predict(self, N, P, K, temperature, humidity, ph, rainfall):
        """
        Bitki tahmini yap

        Args:
            N: Azot (0-140)
            P: Fosfor (0-145)
            K: Potasyum (0-205)
            temperature: Sicaklik (8-44 C)
            humidity: Nem (%14-100)
            ph: pH degeri (3.5-10)
            rainfall: Yagis (20-300 mm)

        Returns:
            Tahmini bitki adi
        """
        # Veriyi hazirla
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        # Olceklendir
        features_scaled = self.scaler.transform(features)

        # Tahmin yap
        prediction = self.model.predict(features_scaled)

        # Sinif adina cevir
        crop_name = self.label_encoder.inverse_transform(prediction)[0]

        return crop_name

    def predict_with_probability(self, N, P, K, temperature, humidity, ph, rainfall):
        """Olasilikla birlikte tahmin yap"""
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        features_scaled = self.scaler.transform(features)

        # Tahmin ve olasiliklar
        prediction = self.model.predict(features_scaled)
        probabilities = self.model.predict_proba(features_scaled)

        # En yuksek olasilikli sinif
        crop_name = self.label_encoder.inverse_transform(prediction)[0]
        confidence = probabilities[0][prediction[0]] * 100

        # Top 3 oneri
        top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
        top_3_crops = self.label_encoder.inverse_transform(top_3_indices)
        top_3_probs = probabilities[0][top_3_indices] * 100

        return crop_name, confidence, list(zip(top_3_crops, top_3_probs))


def print_header(text):
    """Baslik yazdir"""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70)


def get_float_input(prompt, min_val, max_val):
    """Kullanicidan sayi girisi al"""
    while True:
        try:
            value = float(input(prompt))
            if min_val <= value <= max_val:
                return value
            else:
                print(f"  Lutfen {min_val} ile {max_val} arasinda bir deger girin!")
        except ValueError:
            print("  Lutfen gecerli bir sayi girin!")


def interactive_mode():
    """Interaktif mod - kullanici girdisi"""
    print_header("ARTAR - INTERAKTIF BITKI TAHMINI")

    print("\nToprak ve iklim verilerinizi girin:\n")

    N = get_float_input("1. Azot (N) [0-140]: ", 0, 140)
    P = get_float_input("2. Fosfor (P) [0-145]: ", 0, 145)
    K = get_float_input("3. Potasyum (K) [0-205]: ", 0, 205)
    temperature = get_float_input("4. Sicaklik (C) [8-44]: ", 8, 44)
    humidity = get_float_input("5. Nem (%%) [14-100]: ", 14, 100)
    ph = get_float_input("6. pH [3.5-10]: ", 3.5, 10)
    rainfall = get_float_input("7. Yagis (mm) [20-300]: ", 20, 300)

    print("\n" + "-"*70)
    print("Tahmin yapiliyor...")

    # Tahmin yap
    predictor = CropPredictor()
    crop, confidence, top_3 = predictor.predict_with_probability(
        N, P, K, temperature, humidity, ph, rainfall
    )

    # Sonuclari goster
    print_header("TAHMIN SONUCU")

    print(f"\nONERILEN BITKI: {crop.upper()}")
    print(f"Guven Skoru: {confidence:.2f}%")

    print("\nAlternatif Oneriler:")
    for i, (crop_name, prob) in enumerate(top_3, 1):
        stars = "*" * int(prob / 20)
        print(f"  {i}. {crop_name:<15} {prob:>6.2f}% {stars}")

    print("\n" + "="*70)


def demo_mode():
    """Demo mod - ornek senaryolar"""
    print_header("ARTAR - DEMO SENARYOLARI")

    predictor = CropPredictor()

    scenarios = [
        {
            "name": "Yuksek Nem & Bol Yagis (Pirinc Kosullari)",
            "values": [80, 50, 40, 24, 82, 6.5, 240]
        },
        {
            "name": "Duşuk Nem & Az Yagis (Nohut Kosullari)",
            "values": [40, 60, 80, 20, 17, 7.0, 65]
        },
        {
            "name": "Orta Koşullar (Misir)",
            "values": [80, 40, 20, 27, 65, 6.0, 110]
        },
        {
            "name": "Tropik Koşullar (Muz)",
            "values": [100, 75, 50, 27, 80, 5.5, 100]
        },
        {
            "name": "Yuksek Mineral (Pamuk)",
            "values": [120, 45, 40, 24, 80, 7.5, 70]
        }
    ]

    for i, scenario in enumerate(scenarios, 1):
        print(f"\n{'='*70}")
        print(f"SENARYO {i}: {scenario['name']}")
        print('='*70)

        N, P, K, temp, hum, ph, rain = scenario['values']

        print(f"\nKoşullar:")
        print(f"  N={N}, P={P}, K={K}, Sicaklik={temp}C")
        print(f"  Nem={hum}%, pH={ph}, Yagis={rain}mm")

        crop, confidence, top_3 = predictor.predict_with_probability(
            N, P, K, temp, hum, ph, rain
        )

        print(f"\n>>> TAHMIN: {crop.upper()} ({confidence:.1f}% guven)")
        print(f"\nTop 3 Oneri:")
        for j, (crop_name, prob) in enumerate(top_3, 1):
            bar = "#" * int(prob / 5)
            print(f"  {j}. {crop_name:<15} {prob:>5.1f}% [{bar}]")


def quick_test():
    """Hizli test - tek tahmin"""
    print_header("ARTAR - HIZLI TEST")

    predictor = CropPredictor()

    # Ornek degerler
    print("\nOrnek Degerler (Pirinc icin ideal):")
    print("  N=80, P=50, K=40, Sicaklik=24C")
    print("  Nem=82%, pH=6.5, Yagis=240mm")

    crop = predictor.predict(80, 50, 40, 24, 82, 6.5, 240)

    print(f"\n>>> Tahmin: {crop.upper()}")
    print("\n" + "="*70)


def main():
    """Ana menu"""
    print_header("ARTAR - BITKI TAHMIN SISTEMI")

    print("\nModel Bilgileri:")
    print("  Algoritma: Random Forest")
    print("  Dogruluk: 99.55%")
    print("  Bitki Sayisi: 22")

    print("\nMod Seciniz:")
    print("  1. Interaktif Mod (Kendi verilerinizi girin)")
    print("  2. Demo Mod (5 ornek senaryo)")
    print("  3. Hizli Test (Tek ornek)")
    print("  4. Cikis")

    while True:
        choice = input("\nSeciminiz (1-4): ")

        if choice == "1":
            interactive_mode()
        elif choice == "2":
            demo_mode()
        elif choice == "3":
            quick_test()
        elif choice == "4":
            print("\nCikiliyor...")
            break
        else:
            print("Lutfen 1-4 arasinda bir secim yapin!")

        if choice in ["1", "2", "3"]:
            cont = input("\nDevam etmek istiyor musunuz? (e/h): ")
            if cont.lower() != 'e':
                print("\nCikiliyor...")
                break


if __name__ == "__main__":
    import sys
    if sys.platform == 'win32':
        import os
        os.system('chcp 65001 > nul')

    main()
