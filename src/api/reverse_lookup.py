# -*- coding: utf-8 -*-
"""
Ters Arama - Bitki için Ideal Koşulları Bul
Kullanıcı bitki seçer, sistem ideal N, P, K, sıcaklık vb. değerleri gösterir
"""

import pandas as pd
from pathlib import Path

def get_ideal_conditions(crop_name):
    """
    Seçilen bitki için ideal toprak ve iklim koşullarını döndür

    Args:
        crop_name (str): Bitki adı (örn: "rice", "wheat")

    Returns:
        dict: İdeal koşullar veya None
    """
    # Veri setini yükle
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / "data" / "raw" / "Crop_recommendation.csv"

    df = pd.read_csv(data_path)

    # Bitki adını küçük harfe çevir
    crop_name = crop_name.lower()

    # O bitkiye ait tüm örnekleri filtrele
    crop_data = df[df['label'].str.lower() == crop_name]

    if crop_data.empty:
        return None

    # İdeal koşullar (ortalama değerler)
    ideal = {
        "crop": crop_name.title(),
        "conditions": {
            "N": {
                "ideal": round(crop_data['N'].mean(), 1),
                "min": int(crop_data['N'].min()),
                "max": int(crop_data['N'].max())
            },
            "P": {
                "ideal": round(crop_data['P'].mean(), 1),
                "min": int(crop_data['P'].min()),
                "max": int(crop_data['P'].max())
            },
            "K": {
                "ideal": round(crop_data['K'].mean(), 1),
                "min": int(crop_data['K'].min()),
                "max": int(crop_data['K'].max())
            },
            "temperature": {
                "ideal": round(crop_data['temperature'].mean(), 1),
                "min": round(crop_data['temperature'].min(), 1),
                "max": round(crop_data['temperature'].max(), 1)
            },
            "humidity": {
                "ideal": round(crop_data['humidity'].mean(), 1),
                "min": round(crop_data['humidity'].min(), 1),
                "max": round(crop_data['humidity'].max(), 1)
            },
            "ph": {
                "ideal": round(crop_data['ph'].mean(), 1),
                "min": round(crop_data['ph'].min(), 1),
                "max": round(crop_data['ph'].max(), 1)
            },
            "rainfall": {
                "ideal": round(crop_data['rainfall'].mean(), 1),
                "min": round(crop_data['rainfall'].min(), 1),
                "max": round(crop_data['rainfall'].max(), 1)
            }
        },
        "sample_count": len(crop_data)
    }

    return ideal


def get_all_crops():
    """Tüm bitki isimlerini döndür"""
    base_dir = Path(__file__).parent.parent.parent
    data_path = base_dir / "data" / "raw" / "Crop_recommendation.csv"

    df = pd.read_csv(data_path)
    crops = sorted(df['label'].unique().tolist())

    return crops


if __name__ == "__main__":
    # Test
    print("=== TERS ARAMA TEST ===\n")

    # Pirinç için ideal koşullar
    rice = get_ideal_conditions("rice")
    print(f"Bitki: {rice['crop']}")
    print(f"Örnek Sayısı: {rice['sample_count']}\n")

    print("İdeal Koşullar:")
    for param, values in rice['conditions'].items():
        print(f"  {param:12} -> İdeal: {values['ideal']:6.1f}  (Min: {values['min']:6.1f}, Max: {values['max']:6.1f})")

    print("\n" + "="*50)

    # Tüm bitkiler
    crops = get_all_crops()
    print(f"\nToplam {len(crops)} bitki:")
    print(", ".join(crops))
