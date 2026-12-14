# scripts/fit.py

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from category_encoders import CatBoostEncoder
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from catboost import CatBoostClassifier
import yaml
import os
import joblib

# обучение модели
def fit_model():

    # 2.1 — загрузка гиперпараметров
    with open('params.yaml', 'r') as fd:
        params = yaml.safe_load(fd)

    # 2.2 — загрузка результатов предыдущего шага
    data = pd.read_csv('data/initial_data.csv')

    y = data.pop(params['target_col'])
    X = data.drop(columns=[params['index_col']], errors='ignore')

    # 2.3 — подготовка признаков
    cat_features = X.select_dtypes(include=['object', 'string'])
    is_binary = cat_features.nunique() == 2

    binary_cols = cat_features.columns[is_binary].tolist()
    other_cat_cols = cat_features.columns[~is_binary].tolist()
    num_cols = X.select_dtypes(include=['float']).columns.tolist()

    # Создание предобработчика
    preprocessor = ColumnTransformer(
        [
            ('binary', OneHotEncoder(
                drop=params['one_hot_drop']
            ), binary_cols),

            ('cat', CatBoostEncoder(
                return_df=False
            ), other_cat_cols),

            ('num', StandardScaler(), num_cols)
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )

    # Создание модели
    model = CatBoostClassifier(
        auto_class_weights=params['auto_class_weights']
    )

    # Создание пайплайна
    pipeline = Pipeline(
        [
            ('preprocessor', preprocessor),
            ('model', model)
        ]
    )

    # Обучение модели
    pipeline.fit(X, y)

    # 2.4 — сохранение обученной модели
    os.makedirs('models', exist_ok=True)

    with open('models/fitted_model.pkl', 'wb') as fd:
        joblib.dump(pipeline, fd)


if __name__ == '__main__':
    fit_model()