# scripts/evaluate.py

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib
import json
import yaml
import os

# оценка качества модели
def evaluate_model():
    
    # 1. Загрузка гиперпараметров
    with open('params.yaml', 'r') as fd:
        params = yaml.safe_load(fd)

    # 2. Загрузка данных
    data = pd.read_csv('data/initial_data.csv')

    X = data.drop(columns=[params['target_col']])
    y = data[params['target_col']]

    # Загрузка обученной модели
    with open('models/fitted_model.pkl', 'rb') as fd:
        pipeline = joblib.load(fd)

    # 3. Кросс-валидация
    cv_strategy = StratifiedKFold(
        n_splits=params['n_splits']
    )

    cv_res = cross_validate(
        pipeline,
        X,
        y,
        cv=cv_strategy,
        n_jobs=params['n_jobs'],
        scoring=params['metrics']
    )

    # Усреднение результатов
    for key, value in cv_res.items():
        cv_res[key] = round(float(value.mean()), 3)

    # 4. Сохранение результатов
    os.makedirs('cv_results', exist_ok=True)

    with open('cv_results/cv_res.json', 'w') as fd:
        json.dump(cv_res, fd, indent=4)

 

if __name__ == '__main__':
    evaluate_model()