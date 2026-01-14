"""
Veri Analiz Modülü - ARTAR Akıllı Tarım Projesi
Crop Recommendation veri setinin detaylı analizini yapar
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class CropDataAnalyzer:
    """
    Tarımsal veri seti analiz sınıfı
    """

    def __init__(self, data_path: str):
        """
        Args:
            data_path: CSV dosyasının yolu
        """
        self.data_path = Path(data_path)
        self.df = None
        self.numeric_features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

    def load_data(self):
        """Veri setini yükle"""
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✓ Veri seti başarıyla yüklendi!")
            print(f"  Boyut: {self.df.shape[0]} satır x {self.df.shape[1]} sütun")
            return self.df
        except Exception as e:
            print(f"✗ Hata: {e}")
            return None

    def get_basic_info(self):
        """Temel veri bilgilerini göster"""
        if self.df is None:
            print("Önce veri setini yükleyin!")
            return

        print("\n" + "="*70)
        print("VERİ SETİ TEmel BİLGİLER")
        print("="*70)

        print(f"\n📊 Boyut: {self.df.shape[0]} satır, {self.df.shape[1]} sütun")
        print(f"📋 Sütunlar: {', '.join(self.df.columns.tolist())}")

        print("\n🔍 Eksik Değerler:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("  ✓ Hiç eksik değer yok!")
        else:
            print(missing[missing > 0])

        print("\n🏷️  Bitki Türleri:")
        print(f"  Toplam: {self.df['label'].nunique()} farklı tür")
        print(f"  Türler: {', '.join(self.df['label'].unique()[:10])}...")

        return self.df.info()

    def get_statistical_summary(self):
        """İstatistiksel özet"""
        if self.df is None:
            return None

        print("\n" + "="*70)
        print("İSTATİSTİKSEL ÖZET")
        print("="*70)

        summary = self.df[self.numeric_features].describe()
        print(summary.round(2))

        return summary

    def analyze_target_distribution(self):
        """Hedef değişken (bitki türü) dağılımını analiz et"""
        if self.df is None:
            return None

        print("\n" + "="*70)
        print("BİTKİ TÜRLERİ DAĞILIMI")
        print("="*70)

        crop_counts = self.df['label'].value_counts()
        print(crop_counts)

        # Dağılım kontrolü
        max_count = crop_counts.max()
        min_count = crop_counts.min()
        ratio = max_count / min_count

        print(f"\n📈 En çok: {crop_counts.index[0]} ({max_count} örnek)")
        print(f"📉 En az: {crop_counts.index[-1]} ({min_count} örnek)")
        print(f"⚖️  Denge oranı: {ratio:.2f}")

        if ratio < 2:
            print("  ✓ Veri seti dengeli!")
        else:
            print("  ⚠️  Veri dengesizliği var, dikkat!")

        return crop_counts

    def analyze_correlations(self):
        """Özellikler arası korelasyon analizi"""
        if self.df is None:
            return None

        print("\n" + "="*70)
        print("KORELASYON ANALİZİ")
        print("="*70)

        correlation_matrix = self.df[self.numeric_features].corr()
        print(correlation_matrix.round(3))

        # Yüksek korelasyonları bul
        high_corr = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                if abs(correlation_matrix.iloc[i, j]) > 0.7:
                    high_corr.append(
                        (correlation_matrix.columns[i],
                         correlation_matrix.columns[j],
                         correlation_matrix.iloc[i, j])
                    )

        if high_corr:
            print("\n⚠️  Yüksek Korelasyonlar (>0.7):")
            for feat1, feat2, corr_val in high_corr:
                print(f"  {feat1} <-> {feat2}: {corr_val:.3f}")
        else:
            print("\n✓ Yüksek korelasyon yok, özellikler bağımsız!")

        return correlation_matrix

    def detect_outliers(self):
        """Aykırı değerleri tespit et (IQR yöntemi)"""
        if self.df is None:
            return None

        print("\n" + "="*70)
        print("AYKIRI DEĞER ANALİZİ (IQR Yöntemi)")
        print("="*70)

        outlier_counts = {}

        for col in self.numeric_features:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            outlier_counts[col] = len(outliers)

            if len(outliers) > 0:
                percentage = (len(outliers) / len(self.df)) * 100
                print(f"  {col}: {len(outliers)} aykırı değer (%{percentage:.2f})")

        total_outliers = sum(outlier_counts.values())
        print(f"\n📊 Toplam aykırı değer: {total_outliers}")

        return outlier_counts

    def get_crop_requirements(self, crop_name: str = None):
        """Belirli bir bitki için gereksinimler"""
        if self.df is None:
            return None

        if crop_name:
            crop_data = self.df[self.df['label'] == crop_name]
            if len(crop_data) == 0:
                print(f"⚠️  '{crop_name}' bulunamadı!")
                return None

            print(f"\n{'='*70}")
            print(f"{crop_name.upper()} İÇİN GEREKSİNİMLER")
            print('='*70)

            requirements = crop_data[self.numeric_features].agg(['mean', 'std', 'min', 'max'])
            print(requirements.round(2))

            return requirements
        else:
            # Tüm bitkiler için ortalama gereksinimler
            all_requirements = self.df.groupby('label')[self.numeric_features].mean()
            return all_requirements.round(2)

    def generate_full_report(self):
        """Tam kapsamlı analiz raporu"""
        print("\n" + "="*70)
        print("ARTAR - TARIMSAL VERİ SETİ ANALİZ RAPORU")
        print("="*70)

        if self.df is None:
            self.load_data()

        self.get_basic_info()
        self.get_statistical_summary()
        self.analyze_target_distribution()
        self.analyze_correlations()
        self.detect_outliers()

        print("\n" + "="*70)
        print("Analiz tamamlandi!")
        print("="*70)


def main():
    """Ana fonksiyon - Test amaçlı"""

    # Veri yolu
    data_path = "../../data/raw/Crop_recommendation.csv"

    # Analyzer oluştur
    analyzer = CropDataAnalyzer(data_path)

    # Tam rapor
    analyzer.generate_full_report()

    # Örnek: Pirinç için gereksinimler
    print("\n")
    analyzer.get_crop_requirements('rice')


if __name__ == "__main__":
    main()
