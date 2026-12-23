# Titanic Survival Classifier

A beginner friendly classification project that trains a scikit-learn pipeline and serves predictions with Streamlit.

## Setup

From the project folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, choose the Python interpreter inside this `venv` and select the same interpreter as the Jupyter notebook kernel.

## Data and training

Download the Kaggle Titanic training CSV and save it as `dataset/train.csv`. It must include the `Survived` target column. Then run:

```powershell
python train.py
```

The script reports holdout metrics, refits the pipeline on all labeled rows, and saves it to `models/titanic_model.joblib`.

## Run the app

```powershell
streamlit run app.py
```

The saved pipeline contains imputation, categorical encoding, scaling, and the classifier, so training and app predictions use the same preprocessing.
