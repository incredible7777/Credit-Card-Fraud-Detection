# Credit Card Fraud Detection

How many fraudulent payments can a model catch before it starts flagging too many genuine purchases?

This Python notebook compares six machine learning models on the same set of credit card transactions. Each model looks at the transaction amount and 28 anonymized features, then predicts whether the payment is genuine or fraudulent.

**In the saved experiment, the multilayer perceptron caught 100 of 108 fraud cases and raised 7 false alarms.** The support vector machine raised just 2 false alarms, but missed 15 fraud cases. The choice between them depends on the cost of missing fraud and the inconvenience of flagging a genuine purchase.

[Open the notebook](Credit%20Card%20Fraud%20Detection%20Using%20Neural%20Networks.ipynb) · [Browse the charts](Output/) · [Run it yourself](#run-it-yourself)

## Why accuracy can be misleading

The [Kaggle dataset from ULB and Worldline](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains **284,807 transactions** made by European cardholders over two days in September 2013. Only **492** were fraudulent.

A model that calls every payment genuine would be **99.83% accurate** and would miss every fraud case. Two questions give a clearer picture.

- **Recall** asks how many of the actual fraud cases the model caught.
- **Precision** asks how many of the model's alerts were actually fraud.

## How the experiment works

1. **Prepare the data.** Each row represents one transaction. The `Class` column gives the correct answer (`0` for genuine, `1` for fraud). The notebook drops `Time`, standardizes `Amount` and keeps the anonymized features `V1` through `V28`.
2. **Make fraud easier to study.** Random undersampling keeps all 492 fraud cases and randomly selects 984 genuine transactions. That gives the models two genuine examples for every fraud example.
3. **Train and compare.** The notebook splits those 1,476 transactions into 1,180 for training and 296 for testing. All six models answer the same 296 test cases.

![Before sampling, the genuine transactions dwarf the fraud cases. After sampling, the counts are 984 genuine and 492 fraudulent.](Output/eda2.PNG)

**Why the sample matters.** Fraud makes up about 0.17% of the original data and 36.5% of this test set. The results below describe this experiment. A bank processing everyday transactions could see a very different proportion of false alarms.

## What the models got right and wrong

The test set contains **108 fraudulent** and **188 genuine** transactions. The table uses the scores printed by the code cells, rounded for readability. Some written summaries in the notebook differ from those outputs.

| Model | Fraud caught | False alarms | Precision | Recall | F1 | ROC AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 97 | 5 | 95.1% | 89.8% | 0.924 | 0.974 |
| Support vector machine | 93 | **2** | **97.9%** | 86.1% | 0.916 | 0.976 |
| Random forest | 94 | 3 | 96.9% | 87.0% | 0.917 | 0.969 |
| XGBoost | 96 | 4 | 96.0% | 88.9% | 0.923 | 0.977 |
| Multilayer perceptron (MLP) | **100** | 7 | 93.5% | **92.6%** | **0.930** | **0.984** |
| Neural network (TensorFlow/Keras) | 96 | 7 | 93.2% | 88.9% | 0.910 | 0.972 |

**F1** combines precision and recall into one score. **ROC AUC** measures how well a model ranks fraudulent transactions above genuine ones across different decision thresholds. Higher scores are better for both.

The last two models are both neural networks. The MLP uses two hidden layers of 100 units each. The Keras model uses four progressively smaller layers (32, 16, 8 and 4 units) and dropout, which randomly switches off units during training.

### How to read the MLP chart

![MLP confusion matrix with 181 genuine payments correctly classified, 7 false alarms, 8 missed frauds and 100 frauds caught.](Output/percept2.PNG)

Read each row from left to right. The top row shows what happened to the 188 genuine payments. The model correctly cleared 181 and flagged 7. The bottom row shows the 108 fraudulent payments. It missed 8 and caught 100.

The model raised 107 alerts in total. That gives **93.5% precision** (100 of 107 alerts) and **92.6% recall** (100 of 108 fraud cases).

[Compare the support vector machine](Output/svm1.PNG) · [Explore the MLP precision-recall curve](Output/percept1.PNG) · [View its ROC curve](Output/percept.PNG)

## Run it yourself

You can read the saved charts and results directly in the [notebook](Credit%20Card%20Fraud%20Detection%20Using%20Neural%20Networks.ipynb) without installing anything. To train the models locally, use a copy of the notebook so you can keep the original outputs for comparison.

### 1. Get the code and data

```bash
git clone https://github.com/incredible7777/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

Download and unzip the [dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Place `creditcard.csv` in the same folder as the notebook. The CSV is not included in this repository.

### 2. Start JupyterLab

Use Python 3.11 in a virtual environment. From the repository folder, run the following commands.

```bash
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the dependencies and start JupyterLab.

```bash
python -m pip install jupyterlab numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost tensorflow keras
python -m jupyterlab
```

### 3. Update three lines in your local copy

The saved notebook used Python 3.8.8 and older library APIs. In the first import cell, use `from IPython.display import HTML` in place of `from IPython.core.display import HTML`.

In section 6, replace `y_pred_nn = model.predict_classes(X_test)` with these two lines.

```python
y_pred_nn_proba = model.predict(X_test, verbose=0).ravel()
y_pred_nn = (y_pred_nn_proba > 0.5).astype(int)
```

In the neural network's AUC cell, remove only `y_pred_nn_proba = model.predict_proba(X_test)`. The probabilities are already available. Leave the earlier scikit-learn models unchanged, then select **Run → Run All Cells**.

## What to try next

The notebook scales the amount and samples transactions before splitting the data. The random sampler also has no fixed seed, so results can vary between runs.

For a more realistic evaluation, split the original data first, fit the scaler on the training data alone and undersample only the training set. Keep the original fraud rate in the test set. Then compare how many false alarms each model produces for every 100 fraud cases it catches.
