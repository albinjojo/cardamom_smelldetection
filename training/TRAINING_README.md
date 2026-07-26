# Cardamom-box training code

This folder contains only the new model-selection code. It is independent of the old model and the IoT firmware.

Expected project layout:

```text
cardomomdetection/
  data/
  training/
    train_best_cardamom_box_model.py
    requirements.txt
```

Training data must use paired session names:

```text
data/normal_air_session01.bmerawdata
data/cardamom_box_session01.bmerawdata
...
data/normal_air_session04.bmerawdata
data/cardamom_box_session04.bmerawdata
```

Run:

```powershell
python -m pip install -r requirements.txt
python train_best_cardamom_box_model.py
```

The script benchmarks Logistic Regression, Random Forest, and Extra Trees; chooses using session 03; and evaluates once using session 04. It stores the selected model in `training/artifacts/`.
