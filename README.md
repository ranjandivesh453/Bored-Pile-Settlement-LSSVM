# Bored Pile Settlement Predictor (LSSVM-PSO / LSSVM-GWO)

Graphical user interface and trained models for the study:

> **Hybrid least squares support vector machine models optimized by metaheuristic algorithms for predicting the load–settlement behavior of large bored piles in Bangkok**

The app predicts the pile-head settlement of a bored pile from its geometry, the SPT soil profile and the applied load
(51 static load tests, 750 load–settlement points, Bangkok subsoil, first loading).

![GUI](docs/gui_screenshot.png)

## Two prediction modes
| Mode | Models | Accuracy | 90% interval |
|---|---|---|---|
| **New pile** (default) | Guided LSSVM-PSO (load-transfer method + LSSVM correction), load-transfer method, LSSVM-PSO; tuned with folds formed by pile, trained on all 51 piles | Leave-one-pile-out: R² = 0.835, RMSE = 2.38 mm (guided LSSVM-PSO) | ± 3.91 mm |
| **Tested pile** (interpolation) | LSSVM, LSSVM-PSO, LSSVM-GWO of the random 80/20 split | 150 testing points of tested piles: R² = 0.979, RMSE = 0.764 mm (LSSVM-PSO) | ± 1.18 mm |

The tested-pile models are valid only for load steps of piles that are already in the database. Do not use them for a new pile.

## Inputs
| Symbol | Description | Unit | Tested range |
|---|---|---|---|
| D | Pile diameter | m | 0.80–1.50 |
| L | Pile length | m | 40.1–70.5 |
| R_c | Clay ratio along the shaft | – | 0.42–1.00 |
| N_c,avg | Average SPT N in clay layers | blows/0.3 m | 8.1–34.3 |
| N_s,avg | Average SPT N in sand layers | blows/0.3 m | 0–63.9 |
| N_tip | SPT N at the pile tip | blows/0.3 m | 20–95 |
| I_tc | Tip-clay index | – | 0–1 |
| σ′v,tip | Vertical effective stress at the tip | kPa | 383–679 |
| Q | Applied load | MN | 0–32.4 |

Output: pile-head settlement s (mm).

## Run locally
```bash
git clone https://github.com/ranjandivesh453/Bored-Pile-Settlement-LSSVM.git
cd Bored-Pile-Settlement-LSSVM
pip install -r requirements.txt
streamlit run app.py
```

## Repository contents
| Path | Content |
|---|---|
| `app.py` | Streamlit GUI |
| `lssvm_model.py` | LSSVM (RBF kernel) class, load-transfer method, guided model and model loader |
| `models/*.joblib` | Trained models (MinMax scaling + LSSVM) saved from the notebook |
| `models/*_weights.npz`, `models/model_params.json` | Same models as plain arrays (α, b, support vectors, scalers, γ, σ); used if the `.joblib` files cannot be unpickled |
| `notebook/` | Jupyter notebook used to train and evaluate the models of the 80/20 split |
| `models/*_new_pile_weights.npz` | Models for a new pile, trained on all 51 piles |
| `analysis/leave_one_pile_out.py` | Leave-one-pile-out validation of all methods in Table 8 of the paper (LSSVM, LSSVM-PSO, LSSVM-GWO, RF, XGBoost, load transfer, guided LSSVM-PSO); needs `xgboost` and `openpyxl` and the data file |

## Notes
For research use. Predictions outside the tested ranges are extrapolations; verify with load tests before design.

## Citation
If you use this tool, please cite the paper (details will be added after publication).

## Contact
Divesh Ranjan Kumar, Department of Civil Engineering, Dayananda Sagar College of Engineering, Bengaluru, India
