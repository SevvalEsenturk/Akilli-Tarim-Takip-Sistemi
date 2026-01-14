"""
Makine Ogrenmesi Model Egitim Modulu - ARTAR Akilli Tarim Projesi
Coklu ML algoritmasi ile model egitimi ve karsilastirma
"""

import pandas as pd
import numpy as np
import pickle
import time
from pathlib import Path
from datetime import datetime

# Sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import cross_val_score

# XGBoost ve LightGBM
import xgboost as xgb
import lightgbm as lgb


class CropModelTrainer:
    """
    Bitki tahmini icin ML model egitim sinifi
    """

    def __init__(self, random_state=42):
        """
        Args:
            random_state: Rastgelelik tohumu
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    def create_models(self):
        """
        Egitilecek modelleri olustur
        """
        print("\n" + "="*60)
        print("MODEL OLUSTURMA")
        print("="*60)

        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=0
            ),

            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=10,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0
            ),

            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=10,
                learning_rate=0.1,
                random_state=self.random_state,
                verbose=0
            ),

            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=10,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1
            )
        }

        print(f"[OK] {len(self.models)} model olusturuldu:")
        for name in self.models.keys():
            print(f"  - {name}")

    def train_single_model(self, name, model, X_train, y_train):
        """
        Tek bir modeli egit

        Args:
            name: Model adi
            model: Model objesi
            X_train: Egitim ozellikleri
            y_train: Egitim etiketleri

        Returns:
            Egitilmis model
        """
        print(f"\n  Egitiliyor: {name}...")
        start_time = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start_time
        print(f"  Tamamlandi: {training_time:.2f} saniye")

        return model, training_time

    def evaluate_model(self, name, model, X_test, y_test):
        """
        Modeli test setinde degerlendır

        Args:
            name: Model adi
            model: Egitilmis model
            X_test: Test ozellikleri
            y_test: Test etiketleri

        Returns:
            dict: Metrikler
        """
        # Tahmin yap
        y_pred = model.predict(X_test)

        # Metrikleri hesapla
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }

        return metrics, y_pred

    def cross_validate_model(self, name, model, X_train, y_train, cv=5):
        """
        Cross-validation ile model performansini test et

        Args:
            name: Model adi
            model: Model objesi
            X_train: Egitim ozellikleri
            y_train: Egitim etiketleri
            cv: Fold sayisi

        Returns:
            float: Ortalama CV skoru
        """
        print(f"  Cross-validation ({cv}-fold)...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, n_jobs=-1)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        print(f"  CV Skor: {cv_mean:.4f} (+/- {cv_std:.4f})")

        return cv_mean, cv_std

    def train_all_models(self, X_train, X_test, y_train, y_test, use_cv=True):
        """
        Tum modelleri egit ve degerlendir

        Args:
            X_train, X_test, y_train, y_test: Veri setleri
            use_cv: Cross-validation kullan mi?
        """
        print("\n" + "="*60)
        print("MODEL EGITIMI VE DEGERLENDIRME")
        print("="*60)

        for name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"MODEL: {name}")
            print(f"{'='*60}")

            # Model egitimi
            trained_model, train_time = self.train_single_model(name, model, X_train, y_train)

            # Cross-validation (opsiyonel)
            cv_mean, cv_std = None, None
            if use_cv:
                cv_mean, cv_std = self.cross_validate_model(name, model, X_train, y_train)

            # Test seti degerlendirmesi
            print(f"  Test seti degerlendirmesi...")
            metrics, y_pred = self.evaluate_model(name, trained_model, X_test, y_test)

            # Sonuclari kaydet
            self.results[name] = {
                'model': trained_model,
                'metrics': metrics,
                'training_time': train_time,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'predictions': y_pred
            }

            # Metrikleri yazdir
            print(f"\n  Test Seti Metrikleri:")
            print(f"    Accuracy:  {metrics['accuracy']:.4f}")
            print(f"    Precision: {metrics['precision']:.4f}")
            print(f"    Recall:    {metrics['recall']:.4f}")
            print(f"    F1-Score:  {metrics['f1_score']:.4f}")

    def compare_models(self):
        """
        Tum modelleri karsilastir
        """
        print("\n" + "="*60)
        print("MODEL KARSILASTIRMASI")
        print("="*60)

        # Sonuclari DataFrame'e donustur
        comparison_data = []

        for name, result in self.results.items():
            row = {
                'Model': name,
                'Accuracy': result['metrics']['accuracy'],
                'Precision': result['metrics']['precision'],
                'Recall': result['metrics']['recall'],
                'F1-Score': result['metrics']['f1_score'],
                'Training Time (s)': result['training_time']
            }

            if result['cv_mean'] is not None:
                row['CV Score'] = result['cv_mean']

            comparison_data.append(row)

        # DataFrame olustur ve sirala
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Accuracy', ascending=False)

        print("\n", df_comparison.to_string(index=False))

        # En iyi modeli bul
        best_idx = df_comparison['Accuracy'].idxmax()
        self.best_model_name = df_comparison.loc[best_idx, 'Model']
        self.best_model = self.results[self.best_model_name]['model']

        print(f"\n[KAZANAN] En iyi model: {self.best_model_name}")
        print(f"Accuracy: {df_comparison.loc[best_idx, 'Accuracy']:.4f}")

        # Hedef kontrolu (%80)
        if df_comparison.loc[best_idx, 'Accuracy'] >= 0.80:
            print("[OK] Hedef accuracy %80'e ulasildi!")
        else:
            print("[UYARI] Hedef accuracy %80'in altinda!")

        return df_comparison

    def save_model(self, model_name=None, save_dir="models/saved_models"):
        """
        Modeli kaydet

        Args:
            model_name: Model adi (None ise en iyi model)
            save_dir: Kaydedilecek dizin
        """
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.results[model_name]['model']

        # Dizin olustur
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)

        # Model dosya adi
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model_name.replace(' ', '_')}_{timestamp}.pkl"
        filepath = save_path / filename

        # Modeli kaydet
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)

        print(f"\n[OK] Model kaydedildi: {filepath}")

        # En iyi modeli ayri olarak kaydet
        if model_name == self.best_model_name:
            best_filepath = save_path / "best_model.pkl"
            with open(best_filepath, 'wb') as f:
                pickle.dump(model, f)
            print(f"[OK] En iyi model kaydedildi: {best_filepath}")

    def save_results(self, save_dir="models"):
        """
        Egitim sonuclarini kaydet

        Args:
            save_dir: Kaydedilecek dizin
        """
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)

        # Sonuclari DataFrame'e donustur
        results_data = []
        for name, result in self.results.items():
            row = {
                'Model': name,
                **result['metrics'],
                'Training_Time': result['training_time']
            }
            if result['cv_mean'] is not None:
                row['CV_Mean'] = result['cv_mean']
                row['CV_Std'] = result['cv_std']
            results_data.append(row)

        df_results = pd.DataFrame(results_data)

        # CSV olarak kaydet
        results_file = save_path / "training_results.csv"
        df_results.to_csv(results_file, index=False)

        print(f"[OK] Sonuclar kaydedildi: {results_file}")

    def generate_classification_report(self, model_name=None, y_test=None, label_encoder=None):
        """
        Detayli siniflandirma raporu olustur

        Args:
            model_name: Model adi (None ise en iyi model)
            y_test: Gercek etiketler
            label_encoder: Label encoder objesi
        """
        if model_name is None:
            model_name = self.best_model_name

        y_pred = self.results[model_name]['predictions']

        print(f"\n{'='*60}")
        print(f"DETAYLI SINIFLANDIRMA RAPORU - {model_name}")
        print(f"{'='*60}")

        # Sinif isimleri
        if label_encoder is not None:
            target_names = label_encoder.classes_
        else:
            target_names = None

        # Classification report
        print(classification_report(y_test, y_pred, target_names=target_names))


def main():
    """
    Test fonksiyonu
    """
    import sys
    sys.path.append('../data_processing')
    from data_preprocessor import CropDataPreprocessor

    print("="*70)
    print("ARTAR - MAKINE OGRENMESI MODEL EGITIMI")
    print("="*70)

    # 1. Veri on isleme
    print("\n[1/4] Veri on isleme...")
    preprocessor = CropDataPreprocessor(test_size=0.2, random_state=42)
    data_path = "../../data/raw/Crop_recommendation.csv"

    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline(data_path)

    # 2. Model trainer olustur
    print("\n[2/4] Model trainer olusturuluyor...")
    trainer = CropModelTrainer(random_state=42)

    # 3. Modelleri olustur ve egit
    print("\n[3/4] Modeller olusturuluyor ve egitiliyor...")
    trainer.create_models()
    trainer.train_all_models(X_train, X_test, y_train, y_test, use_cv=True)

    # 4. Modelleri karsilastir ve kaydet
    print("\n[4/4] Karsilastirma ve kaydetme...")
    df_comparison = trainer.compare_models()

    # En iyi modeli kaydet
    trainer.save_model()
    trainer.save_results()

    # Detayli rapor
    trainer.generate_classification_report(
        y_test=y_test,
        label_encoder=preprocessor.label_encoder
    )

    print("\n" + "="*70)
    print("EGITIM TAMAMLANDI!")
    print("="*70)


if __name__ == "__main__":
    main()
