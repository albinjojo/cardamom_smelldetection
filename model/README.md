# Cardamom model workspace

This folder trains the replacement **Cardamom vs Air** model.  It deliberately does not use the old model or its metrics.

## Dataset layout

Raw recordings live in the sibling `../../cardomomdetection/data` folder.  For valid training, name new files as follows:

```text
data/
  air_session01.bmerawdata
  cardamom_session01.bmerawdata
  air_session02.bmerawdata
  cardamom_session02.bmerawdata
  air_session03.bmerawdata
  cardamom_session03.bmerawdata
  air_session04.bmerawdata
  cardamom_session04.bmerawdata
```

Each matching session number is one collection round: same day, room and sensor setup, with separate Air and Cardamom recordings.  Record on at least four different days or conditions.

The existing `cardamom1.bmerawdata` and `clean_air.bmerawdata` files can be inspected, but they are one session each and cannot support honest session-held-out training.

## Commands

```powershell
python -m pip install -r requirements.txt
python train_cardamom_detector.py inspect --data-dir ..\data
python train_cardamom_detector.py train --data-dir ..\data --train-sessions 01,02 --validation-session 03 --test-session 04
```

`train` stops if a split is missing a class, contains invalid data, or uses overlapping session IDs.  It creates `artifacts/` only after a valid held-out evaluation.
