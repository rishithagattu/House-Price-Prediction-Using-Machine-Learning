# House-Price-Prediction-Using-Machine-Learning

This project trains and compares four regression algorithms on Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset:

- Linear Regression
- Decision Tree
- Random Forest
- XGBoost

It reports **MAE, MSE, RMSE, and RÂ²**, and saves the best model by RMSE.

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Get the Kaggle data

Accept the competition rules and configure the Kaggle CLI/API, then run:

```powershell
New-Item -ItemType Directory -Force data
kaggle competitions download -c house-prices-advanced-regression-techniques -p data
Expand-Archive data\house-prices-advanced-regression-techniques.zip -DestinationPath data -Force
```

The script expects `data/train.csv`, where `SalePrice` is the target. The Kaggle test file is not used because it has no labels for calculating metrics.

## Train and compare models

```powershell
.\.venv\Scripts\python.exe train.py
```

Optional arguments:

```powershell
.\.venv\Scripts\python.exe train.py --data data/train.csv --output-dir outputs --test-size 0.2
```

## Outputs

- `outputs/metrics.csv`: model comparison with MAE, MSE, RMSE, and RÂ².
- `outputs/best_model.joblib`: fitted preprocessing + best estimator pipeline.
- `outputs/model_metadata.json`: training configuration and selected model.

The split uses 80% training data and 20% test data with `random_state=42`. Numeric missing values are median-imputed; categorical values are most-frequent-imputed and one-hot encoded. `Id` is excluded because it is an identifier, not a property feature.

