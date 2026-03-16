"""
train_model.py — Entraînement des modèles ML et DL
==================================================

Ce script prépare les données historiques, applique le feature engineering (avec data augmentation),
entraîne plusieurs familles de modèles (Baselines, ML, DL) avec un Grid Search,
et sauvegarde le meilleur modèle.
"""

import json
import random
import warnings
import colorsys
import argparse
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# Import historical data and delta_e from backtest.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from backtest import PREDICTED_SEASON_DATA, ACTUAL_SEASON_DATA, delta_e, MATCH_THRESHOLDS

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
#  1. Feature Engineering & Data Preparation
# ─────────────────────────────────────────────────────────────────────────────

def rgb_to_hsl(r: int, g: int, b: int) -> tuple:
    h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    return round(h * 360, 1), round(s * 100, 1), round(l * 100, 1)

def hex_to_rgb(hex_code: str) -> tuple:
    h = hex_code.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_hex(r: int, g: int, b: int) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(r), int(g), int(b))

def augment_color(r, g, b, noise=15):
    """Ajoute du bruit aux canaux RGB pour la data augmentation."""
    ar = max(0, min(255, r + random.randint(-noise, noise)))
    ag = max(0, min(255, g + random.randint(-noise, noise)))
    ab = max(0, min(255, b + random.randint(-noise, noise)))
    return ar, ag, ab

def create_dataset():
    """
    Crée un dataset à partir des prédictions historiques, avec rééquilibrage.
    """
    positives = []
    negatives = []
    
    for season_id, pred_data in PREDICTED_SEASON_DATA.items():
        actual_data = ACTUAL_SEASON_DATA[season_id]["colors"]
        
        for p_color in pred_data["colors"]:
            is_trend = 0
            best_de = float('inf')
            for a_color in actual_data:
                de = delta_e(p_color["hex"], a_color["hex"])
                if de < best_de:
                    best_de = de
            
            if best_de <= MATCH_THRESHOLDS["approx"]:
                is_trend = 1
                
            # Score de popularité initiale
            initial_score = round(100 - (p_color["rank"] - 1) * 7.5, 1)
            r, g, b = hex_to_rgb(p_color["hex"])
            
            record = {
                "hex": p_color["hex"],
                "r": r, "g": g, "b": b,
                "family": p_color["family"],
                "initial_score": initial_score,
                "is_trend": is_trend,
                "season": season_id
            }
            if is_trend == 1:
                positives.append(record)
            else:
                negatives.append(record)

    records = []
    
    # 1. Augment positives to reach ~2000
    aug_per_pos = max(1, 2000 // max(1, len(positives)))
    for p in positives:
        records.append(p)
        for _ in range(aug_per_pos):
            ar, ag, ab = augment_color(p["r"], p["g"], p["b"], noise=15)
            records.append({
                "hex": rgb_to_hex(ar, ag, ab),
                "r": ar, "g": ag, "b": ab,
                "family": p["family"],
                "initial_score": float(p["initial_score"]) + random.uniform(-5, 5),
                "is_trend": 1,
                "season": p["season"]
            })
            
    # 2. Augment existing negatives 
    aug_per_neg = max(1, 500 // max(1, len(negatives))) if len(negatives) > 0 else 0
    for n in negatives:
        records.append(n)
        for _ in range(aug_per_neg):
            ar, ag, ab = augment_color(n["r"], n["g"], n["b"], noise=15)
            records.append({
                "hex": rgb_to_hex(ar, ag, ab),
                "r": ar, "g": ag, "b": ab,
                "family": n["family"],
                "initial_score": float(n["initial_score"]) + random.uniform(-5, 5),
                "is_trend": 0,
                "season": n["season"]
            })
            
    # 3. Fill the rest of the negatives with completely random colors to perfectly balance the 2 classes
    target_pos = len([r for r in records if r["is_trend"] == 1])
    current_neg = len([r for r in records if r["is_trend"] == 0])
    needed_neg = target_pos - current_neg
    
    # Add random colors
    if needed_neg > 0:
        for _ in range(needed_neg):
            ar = random.randint(0, 255)
            ag = random.randint(0, 255)
            ab = random.randint(0, 255)
            records.append({
                "hex": rgb_to_hex(ar, ag, ab),
                "r": ar, "g": ag, "b": ab,
                "family": "Random", 
                "initial_score": random.uniform(5, 45), # Score faible reflétant le non-succès
                "is_trend": 0,
                "season": "random"
            })

    df = pd.DataFrame(records)
    
    # Feature Engineering : Ajout de H, S, L
    df['h'], df['s'], df['l'] = zip(*df.apply(lambda row: rgb_to_hsl(row['r'], row['g'], row['b']), axis=1))
    
    return df

# ─────────────────────────────────────────────────────────────────────────────
#  2. Model Training & Selection
# ─────────────────────────────────────────────────────────────────────────────

def train_and_select_models(df):
    print(f"📊 Dataset généré : {len(df)} échantillons")
    print(df['is_trend'].value_counts(normalize=True))
    
    # Features & Target
    X = df[['r', 'g', 'b', 'h', 's', 'l', 'initial_score', 'family']]
    y = df['is_trend']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Preprocessing
    numeric_features = ['r', 'g', 'b', 'h', 's', 'l', 'initial_score']
    categorical_features = ['family']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Imports des modèles
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    
    from sklearn.neural_network import MLPClassifier
    
    # ── Famille 1 : Baselines (3 modèles)
    baselines = {
        "Dummy (Baseline)": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', DummyClassifier(strategy='prior'))]),
        "Logistic Regression": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', LogisticRegression(max_iter=1000))]),
        "Gaussian Naive Bayes": Pipeline(steps=[
            ('preprocessor', preprocessor),
            # GaussianNB doesn't support sparse matrices easily from OneHotEncoder without converting to dense
            # So a quick wrapper or just ignore categorical for it, or use DenseTransformer
        ])
    }
    
    # We will exclude GaussianNB from dense requirement by converting
    from sklearn.base import TransformerMixin, BaseEstimator
    class DenseTransformer(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None, **fit_params):
            return self
        def transform(self, X, y=None, **fit_params):
            return X.toarray() if hasattr(X, "toarray") else X
            
    baselines["Gaussian Naive Bayes"] = Pipeline(steps=[
        ('preprocessor', preprocessor), 
        ('to_dense', DenseTransformer()), 
        ('classifier', GaussianNB())
    ])
    
    # ── Famille 2 : Machine Learning (3 modèles)
    ml_models = {
        "Random Forest": {
            "pipeline": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', RandomForestClassifier(random_state=42))]),
            "params": {
                'classifier__n_estimators': [50, 100],
                'classifier__max_depth': [None, 10, 20]
            }
        },
        "Gradient Boosting": {
            "pipeline": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', GradientBoostingClassifier(random_state=42))]),
            "params": {
                'classifier__n_estimators': [50, 100],
                'classifier__learning_rate': [0.05, 0.1]
            }
        },
        "SVC": {
            "pipeline": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', SVC(probability=True, random_state=42))]),
            "params": {
                'classifier__C': [0.1, 1, 10],
                'classifier__kernel': ['linear', 'rbf']
            }
        }
    }
    
    # ── Famille 3 : Deep Learning (3 architectures)
    dl_models = {
        "MLP (Shallow)": { # Réseau peu profond
            "pipeline": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', MLPClassifier(max_iter=500, random_state=42))]),
            "params": {
                'classifier__hidden_layer_sizes': [(32,), (64,)],
                'classifier__activation': ['relu', 'tanh']
            }
        },
        "MLP (Deep)": { # Réseau profond
            "pipeline": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', MLPClassifier(max_iter=500, random_state=42))]),
            "params": {
                'classifier__hidden_layer_sizes': [(64, 32, 16), (128, 64, 32)],
                'classifier__learning_rate_init': [0.001, 0.01]
            }
        },
        "MLP (Wide)": { # Réseau large
            "pipeline": Pipeline(steps=[('preprocessor', preprocessor), ('classifier', MLPClassifier(max_iter=500, random_state=42))]),
            "params": {
                'classifier__hidden_layer_sizes': [(128,), (256,)],
                'classifier__alpha': [0.0001, 0.001]
            }
        }
    }

    results = []
    best_model = None
    best_f1 = -1
    best_model_name = ""

    print("\n🚀 Entraînement des modèles en cours...\n")

    # Train Baselines
    print("--- 1. BASELINES ---")
    for name, pipeline in baselines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"✅ {name:20s} | Acc: {acc:.2f} | F1: {f1:.2f}")
        results.append({"Family": "Baseline", "Model": name, "Accuracy": acc, "F1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_model_name = name

    # Train ML
    print("\n--- 2. MACHINE LEARNING (Grid Search) ---")
    for name, config in ml_models.items():
        grid = GridSearchCV(config["pipeline"], config["params"], cv=3, scoring='f1', n_jobs=-1)
        grid.fit(X_train, y_train)
        y_pred = grid.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"✅ {name:20s} | Acc: {acc:.2f} | F1: {f1:.2f} | Best Params: {grid.best_params_}")
        results.append({"Family": "Machine Learning", "Model": name, "Accuracy": acc, "F1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_model = grid.best_estimator_
            best_model_name = name

    # Train DL
    print("\n--- 3. DEEP LEARNING (Grid Search) ---")
    for name, config in dl_models.items():
        grid = GridSearchCV(config["pipeline"], config["params"], cv=3, scoring='f1', n_jobs=-1)
        grid.fit(X_train, y_train)
        y_pred = grid.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"✅ {name:20s} | Acc: {acc:.2f} | F1: {f1:.2f} | Best Params: {grid.best_params_}")
        results.append({"Family": "Deep Learning", "Model": name, "Accuracy": acc, "F1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_model = grid.best_estimator_
            best_model_name = name

    print("\n🏆 MEILLEUR MODÈLE :", best_model_name, "avec F1-Score =", round(best_f1, 2))
    
    return best_model, best_model_name, results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="best_trend_model.joblib", help="Fichier de sauvegarde du modèle")
    args = parser.parse_args()

    # 1. Préparation
    print("⏳ Préparation des données (Data Augmentation)...")
    df = create_dataset()
    
    # 2. Entraînement
    model, model_name, results_list = train_and_select_models(df)
    
    # 3. Sauvegarde
    save_path = Path("d:/docaivancity/PGE3/PraticalML/color_trend") / args.save
    joblib.dump(model, save_path)
    
    # Enregistrer les métadonnées pour `analyze.py`
    meta_path = Path("d:/docaivancity/PGE3/PraticalML/color_trend/model_meta.json")
    meta_path.write_text(json.dumps({
        "best_model_name": model_name,
        "features": ['r', 'g', 'b', 'h', 's', 'l', 'initial_score', 'family']
    }))
    
    print(f"\n💾 Modèle sauvegardé sous : {save_path}")
    print(f"💾 Métadonnées sauvegardées sous : {meta_path}")
