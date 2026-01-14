# -*- coding: utf-8 -*-
"""
ARTAR - Veri Seti Analizi
Basit ve hizli veri analizi scripti
"""

import pandas as pd
import sys

# Windows konsol encoding sorununu çöz
if sys.platform == 'win32':
    import os
    os.system('chcp 65001')

def main():
    print("\n" + "="*70)
    print("ARTAR - CROP RECOMMENDATION VERI SETI ANALIZI")
    print("="*70)

    # Veri setini yukle
    data_path = "data/raw/Crop_recommendation.csv"
    print(f"\nVeri yukleniyor: {data_path}")

    try:
        df = pd.read_csv(data_path)
        print("OK - Veri basariyla yuklendi!")
    except Exception as e:
        print(f"HATA: {e}")
        return

    # Temel bilgiler
    print("\n" + "-"*70)
    print("1. TEMEL BILGILER")
    print("-"*70)
    print(f"Toplam satir: {df.shape[0]}")
    print(f"Toplam sutun: {df.shape[1]}")
    print(f"Sutunlar: {', '.join(df.columns.tolist())}")

    # Eksik degerler
    print("\n" + "-"*70)
    print("2. EKSIK DEGERLER")
    print("-"*70)
    missing = df.isnull().sum().sum()
    if missing == 0:
        print("OK - Hic eksik deger yok!")
    else:
        print(f"Toplam eksik deger: {missing}")

    # Bitki turleri
    print("\n" + "-"*70)
    print("3. BITKI TURLERI")
    print("-"*70)
    print(f"Farkli bitki turu sayisi: {df['label'].nunique()}")
    print("\nBitki turleri ve miktarlari:")
    print(df['label'].value_counts())

    # Istatistiksel ozet
    print("\n" + "-"*70)
    print("4. ISTATISTIKSEL OZET")
    print("-"*70)
    numeric_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    print(df[numeric_cols].describe().round(2))

    # Korelasyon
    print("\n" + "-"*70)
    print("5. KORELASYON MATRISI")
    print("-"*70)
    print(df[numeric_cols].corr().round(3))

    # Ornek bitki gereksinimleri
    print("\n" + "-"*70)
    print("6. ORNEK: RICE (PIRINC) GEREKSINIMLERI")
    print("-"*70)
    rice_data = df[df['label'] == 'rice'][numeric_cols]
    print(f"Ornek sayisi: {len(rice_data)}")
    print("\nOrtalama degerler:")
    print(rice_data.mean().round(2))

    print("\n" + "="*70)
    print("ANALIZ TAMAMLANDI!")
    print("="*70)

    # Veri seti ozetini kaydet
    summary_path = "data/processed/data_summary.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("ARTAR - Veri Seti Ozeti\n")
        f.write("="*50 + "\n\n")
        f.write(f"Satir sayisi: {df.shape[0]}\n")
        f.write(f"Sutun sayisi: {df.shape[1]}\n")
        f.write(f"Bitki turu sayisi: {df['label'].nunique()}\n")
        f.write(f"Eksik deger: {missing}\n\n")
        f.write("Bitki turleri:\n")
        f.write(str(df['label'].value_counts()))

    print(f"\nOzet dosya kaydedildi: {summary_path}")


if __name__ == "__main__":
    main()
