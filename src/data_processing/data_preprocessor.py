"""
Veri On Isleme Modulu - ARTAR Akilli Tarim Projesi
Veri temizleme, olceklendirme ve hazırlama islemleri
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from pathlib import Path


class CropDataPreprocessor:
    """
    Tarimsal veri seti on isleme sinifi
    """

    def __init__(self, test_size=0.2, random_state=42):
        """
        Args:
            test_size: Test seti orani (0-1 arasi)
            random_state: Rastgelelik tohumu (reproducibility icin)
        """
        self.test_size = test_size
        self.random_state = random_state

        # Scaler ve encoder
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        # Feature isimleri
        self.feature_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        self.target_column = 'label'

        # Veri setleri
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None

    def load_data(self, data_path):
        """
        Veri setini yukle

        Args:
            data_path: CSV dosyasinin yolu

        Returns:
            DataFrame
        """
        try:
            df = pd.read_csv(data_path)
            print(f"[OK] Veri yuklendi: {df.shape[0]} satir, {df.shape[1]} sutun")
            return df
        except Exception as e:
            print(f"[HATA] Veri yukleme hatasi: {e}")
            return None

    def check_data_quality(self, df):
        """
        Veri kalitesini kontrol et

        Args:
            df: DataFrame

        Returns:
            bool: Veri kalitesi OK ise True
        """
        print("\n" + "="*60)
        print("VERI KALITESI KONTROLU")
        print("="*60)

        # Eksik deger kontrolu
        missing = df.isnull().sum().sum()
        print(f"Eksik deger: {missing}")

        # Sutunlarin mevcut olup olmadigi
        required_cols = self.feature_columns + [self.target_column]
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            print(f"[HATA] Eksik sutunlar: {missing_cols}")
            return False

        print("[OK] Tum gerekli sutunlar mevcut")

        # Hedef degisken kontrolu
        n_classes = df[self.target_column].nunique()
        print(f"Sinif sayisi: {n_classes}")

        return True

    def split_data(self, df):
        """
        Veriyi egitim ve test setlerine ayir

        Args:
            df: DataFrame
        """
        print("\n" + "="*60)
        print("VERI AYIRMA (Train-Test Split)")
        print("="*60)

        # Feature ve target ayirimi
        X = df[self.feature_columns]
        y = df[self.target_column]

        # Train-test split (stratified)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y  # Her siniftan esit oranda
        )

        print(f"Egitim seti: {self.X_train.shape[0]} ornek")
        print(f"Test seti: {self.X_test.shape[0]} ornek")
        print(f"Train/Test orani: {(1-self.test_size)*100:.0f}% / {self.test_size*100:.0f}%")

        # Sinif dagilimini kontrol et
        print("\nEgitim seti sinif dagilimi:")
        print(self.y_train.value_counts().head(5))

    def scale_features(self):
        """
        Ozellikleri olceklendir (standardization)
        """
        print("\n" + "="*60)
        print("FEATURE SCALING (Standardization)")
        print("="*60)

        # Scaler'i egitim verisi uzerinde fit et
        self.scaler.fit(self.X_train)

        # Hem egitim hem test verisini transform et
        self.X_train_scaled = self.scaler.transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        print("[OK] Ozellikler olceklendirildi")
        print(f"Olcekleme yontemi: StandardScaler (mean=0, std=1)")

        # Ornek istatistikler
        print("\nOlceklenmis veri istatistikleri (egitim):")
        scaled_df = pd.DataFrame(self.X_train_scaled, columns=self.feature_columns)
        print(scaled_df.describe().round(2))

    def encode_labels(self):
        """
        Hedef degiskeni encode et
        """
        print("\n" + "="*60)
        print("LABEL ENCODING")
        print("="*60)

        # Encoder'i tum etiketler uzerinde fit et
        self.label_encoder.fit(self.y_train)

        # Egitim ve test etiketlerini encode et
        self.y_train_encoded = self.label_encoder.transform(self.y_train)
        self.y_test_encoded = self.label_encoder.transform(self.y_test)

        print(f"[OK] Etiketler encode edildi")
        print(f"Toplam sinif sayisi: {len(self.label_encoder.classes_)}")
        print(f"\nOrnek eslesmeler:")
        for i, crop in enumerate(self.label_encoder.classes_[:5]):
            print(f"  {crop} -> {i}")

    def get_processed_data(self):
        """
        Islenmis verileri dondur

        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        return (
            self.X_train_scaled,
            self.X_test_scaled,
            self.y_train_encoded,
            self.y_test_encoded
        )

    def get_original_data(self):
        """
        Olceklenmemis verileri dondur

        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        return (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        )

    def save_preprocessor(self, save_dir="models"):
        """
        Scaler ve encoder'i kaydet

        Args:
            save_dir: Kaydedilecek dizin
        """
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)

        # Scaler kaydet
        with open(save_path / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)

        # Label encoder kaydet
        with open(save_path / 'label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)

        print(f"\n[OK] Preprocessor kaydedildi: {save_path}")

    def load_preprocessor(self, load_dir="models"):
        """
        Scaler ve encoder'i yukle

        Args:
            load_dir: Yuklenecek dizin
        """
        load_path = Path(load_dir)

        # Scaler yukle
        with open(load_path / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)

        # Label encoder yukle
        with open(load_path / 'label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)

        print(f"[OK] Preprocessor yuklendi: {load_path}")

    def preprocess_pipeline(self, data_path):
        """
        Tam on isleme pipeline'i

        Args:
            data_path: Veri seti yolu

        Returns:
            tuple: Islenmis veri setleri
        """
        print("\n" + "="*70)
        print("ARTAR - VERI ON ISLEME PIPELINE")
        print("="*70)

        # 1. Veri yukleme
        df = self.load_data(data_path)
        if df is None:
            return None

        # 2. Kalite kontrolu
        if not self.check_data_quality(df):
            print("[HATA] Veri kalitesi yetersiz!")
            return None

        # 3. Train-test split
        self.split_data(df)

        # 4. Feature scaling
        self.scale_features()

        # 5. Label encoding
        self.encode_labels()

        # 6. Preprocessor'i kaydet
        self.save_preprocessor()

        print("\n" + "="*70)
        print("ON ISLEME TAMAMLANDI!")
        print("="*70)

        return self.get_processed_data()


def main():
    """
    Test fonksiyonu
    """
    # Veri yolu
    data_path = "../../data/raw/Crop_recommendation.csv"

    # Preprocessor olustur
    preprocessor = CropDataPreprocessor(test_size=0.2, random_state=42)

    # Pipeline calistir
    result = preprocessor.preprocess_pipeline(data_path)

    if result:
        X_train, X_test, y_train, y_test = result
        print(f"\nIslenmis veri setleri:")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"y_test shape: {y_test.shape}")


if __name__ == "__main__":
    main()
