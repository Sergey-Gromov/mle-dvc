# scripts/fit.py

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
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
    cat_cols = X.select_dtypes(
        include=['object', 'string', 'category', 'bool']
    ).columns.tolist()
    num_cols = X.select_dtypes(include=['float']).columns.tolist()

    # Создание предобработчика
    preprocessor = ColumnTransformer(
        [
            ('cat', OneHotEncoder(
                drop=params['one_hot_drop'],
                handle_unknown=params['one_hot_handle_unknown']
            ), cat_cols),

            ('num', StandardScaler(), num_cols)
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )

    # Создание модели
    model = LogisticRegression(
        C=params['C'],
        penalty=params['penalty']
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