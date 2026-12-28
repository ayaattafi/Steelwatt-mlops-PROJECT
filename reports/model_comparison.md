# Comparaison des modèles — prévision à t + 1 h

Champion choisi sur la **RMSE de validation** (septembre – octobre). Le test (novembre – décembre) n'a servi qu'à mesurer, jamais à choisir. MAPE calculée sur les intervalles de plus de 5 kWh.

| Modèle | Type | Val RMSE | Val MAE | Val R² | Val MAPE | Test RMSE | Test MAE | Test R² | Test MAPE | Entraînement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **xgboost** (champion) | tabulaire | 13.11 | 6.59 | 0.824 | 32.3 % | 11.99 | 6.23 | 0.852 | 41.8 % | 1 s |
| lstm | série temporelle | 13.57 | 6.96 | 0.811 | 36.2 % | 12.85 | 6.66 | 0.830 | 45.5 % | 210 s |
| random_forest | tabulaire | 13.79 | 6.74 | 0.805 | 37.6 % | 13.77 | 6.82 | 0.804 | 58.9 % | 2 s |
| arima_fourier | série temporelle | 20.27 | 13.98 | 0.578 | 70.5 % | 19.56 | 13.59 | 0.605 | 102.9 % | 23 s |
| ridge | tabulaire | 22.41 | 13.95 | 0.484 | 77.5 % | 22.34 | 15.76 | 0.485 | 119.7 % | 0 s |
| persistence | tabulaire | 25.20 | 12.50 | 0.348 | 92.5 % | 24.34 | 11.90 | 0.389 | 113.5 % | 0 s |
