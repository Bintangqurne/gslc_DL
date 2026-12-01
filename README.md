# Daily Minimum Temperature Forecasting with RNN and LSTM

**Author:** Ayatullah Bintang Qurne (2802528440), BINUS University
**Course:** Deep Learning: RNN and LSTM case study

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<your-repo>/blob/main/RNN_LSTM_Temperature_Forecasting.ipynb)

> Replace `<your-username>/<your-repo>` in the badge link above with this repository's path so the button opens the notebook directly in Google Colab.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [Repository Structure and How to Run](#6-repository-structure-and-how-to-run)
7. [References](#7-references)

---

## 1. Introduction

Many real-world signals are **sequences**: temperatures, stock prices, sensor readings, text, speech. In a sequence, the order of the values matters, and the next value depends on what came before it. A standard feed-forward network treats every input independently, so it has no memory of the past.

A **Recurrent Neural Network (RNN)** solves this with a hidden state that is passed from one time step to the next:

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$$

The hidden state $h_t$ acts as a summary of everything the network has seen so far. A plain RNN has a weakness, though. During backpropagation through time, the gradient is multiplied by $W_h$ at every step, so it tends to **vanish** (or explode) over long sequences. As a result, the network struggles to learn long-range dependencies.

The **Long Short-Term Memory (LSTM)** network adds a separate **cell state** $c_t$ and three gates that decide what to forget, what to store and what to output:

$$
\begin{aligned}
f_t &= \sigma(W_f[h_{t-1}, x_t] + b_f) && \text{forget gate}\\
i_t &= \sigma(W_i[h_{t-1}, x_t] + b_i) && \text{input gate}\\
\tilde{c}_t &= \tanh(W_c[h_{t-1}, x_t] + b_c) && \text{candidate memory}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t && \text{cell state update}\\
o_t &= \sigma(W_o[h_{t-1}, x_t] + b_o) && \text{output gate}\\
h_t &= o_t \odot \tanh(c_t) && \text{hidden state}
\end{aligned}
$$

The cell state is updated by **addition** rather than repeated multiplication, so gradients can flow across many time steps.

This project applies both a **SimpleRNN** and an **LSTM** to a real forecasting problem and compares them against naive baselines.

---

## 2. Case Description

### Problem

**Predict tomorrow's minimum air temperature from the previous 30 days of daily minimum temperatures.**

### Why it matters

The overnight minimum temperature drives several practical decisions:

* **Agriculture:** frost warnings protect crops and orchards. Farmers need to know if the night will drop near 0 °C.
* **Energy:** heating demand rises on cold nights, and utilities use short-term forecasts to plan supply.
* **Public health:** cold-weather alerts for vulnerable people such as the elderly and the homeless.
* **Transport and infrastructure:** icy-road risk and pipe-freeze warnings.

### Formulation

This is a **univariate, one-step-ahead time-series regression** task:

* **Input:** a window of the last `LOOKBACK = 30` daily values, with shape `(30, 1)`.
* **Output:** one number, the minimum temperature of the next day (°C).
* **Loss:** Mean Squared Error (MSE).
* **Evaluation metrics:** MAE, RMSE and R², reported in °C on a held-out year.

### What counts as success

Temperature tends to stay similar from one day to the next, so a trivial rule like "tomorrow will be the same as today" already performs reasonably well. A recurrent model is only useful if it **beats these naive baselines** on data it has never seen:

1. **Persistence:** tomorrow = today.
2. **30-day mean:** tomorrow = average of the last 30 days.

---

## 3. Data Description

| Property | Value |
|---|---|
| Name | Daily Minimum Temperatures in Melbourne |
| Original source | Australian Bureau of Meteorology |
| Download | <https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv> |
| Period | 1 January 1981 – 31 December 1990 |
| Rows | 3,650 daily observations |
| Columns | `Date` (YYYY-MM-DD), `Temp` (°C) |
| Missing values | 0 empty values; 2 calendar days absent (31 Dec 1984 and 31 Dec 1988) |

### Summary statistics (°C)

| count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|
| 3650 | 11.18 | 4.07 | 0.0 | 8.3 | 11.0 | 14.0 | 26.3 |

### Exploratory analysis

![EDA](images/eda.png)

* **Strong yearly seasonality.** Nights are warmest in December–February (southern-hemisphere summer) and coldest in June–August.
* **High day-to-day noise.** Individual days often jump 3–5 °C away from the seasonal curve.
* **Autocorrelation** confirms that the past is informative:

| Lag (days) | 1 | 2 | 3 | 7 | 14 | 30 | 90 | 180 | 365 |
|---|---|---|---|---|---|---|---|---|---|
| Autocorrelation | 0.775 | 0.631 | 0.586 | 0.576 | 0.540 | 0.483 | 0.002 | −0.501 | 0.533 |

Yesterday is the strongest single predictor (0.775). The value is negative at 180 days (opposite season) and positive again at 365 days (same season last year).

### Pre-processing

1. **Chronological split** (no shuffling, so the model never sees the future during training):
   * Train: 1981–1988 → 2,890 windows
   * Validation: 1989 → 365 windows (used for early stopping)
   * Test: 1990 → 365 windows (used only for the final evaluation)
2. **Min–max scaling to [0, 1]**, fitted on the training data only to avoid data leakage.
3. **Sliding windows** of 30 days → next day.

---

## 4. Performance Analysis

### Models

Both networks share the same structure. Only the recurrent layer is different.

```
Input (30, 1) → [SimpleRNN(64) | LSTM(64)] → Dropout(0.2) → Dense(32, ReLU) → Dense(1)
```

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.001 |
| Loss | MSE |
| Batch size | 32 |
| Max epochs | 100 |
| Early stopping | patience 10 on validation loss, best weights restored |
| Parameters | SimpleRNN model: 6,337 · LSTM model: 19,009 |
| Epochs actually trained | SimpleRNN: 30 · LSTM: 51 |
| Random seed | 42 |

### Training curves

![Loss curves](images/loss.png)

Validation loss flattens and early stopping ends training before the model starts to overfit. The LSTM trains for longer because its gates take more epochs to tune.

### Results on the 1990 test set (unseen data)

| Model | MAE (°C) ↓ | RMSE (°C) ↓ | R² ↑ |
|---|---|---|---|
| Persistence (baseline) | 2.025 | 2.582 | 0.552 |
| 30-day mean (baseline) | 2.041 | 2.684 | 0.515 |
| SimpleRNN | 1.805 | 2.323 | 0.637 |
| **LSTM** | **1.778** | **2.295** | **0.646** |

![Predictions](images/predictions.png)

![Errors](images/errors.png)

### Analysis

1. **Both recurrent models beat the baselines.** Compared with persistence, the LSTM reduces MAE by about **12%** (2.03 → 1.78 °C) and RMSE by about **11%**. R² rises from 0.55 to 0.65. So the models learned more than just copying yesterday's value: they combine information from the whole 30-day window.

2. **LSTM is slightly better than SimpleRNN, but only slightly.** The 30-day window is short, so the vanishing-gradient problem is not severe and SimpleRNN can still use most of the window. The LSTM's advantage would be expected to grow with longer windows (for example 90 or 365 days, to capture the seasonal cycle directly). The LSTM also needs about 3× more parameters and more training epochs.

3. **The LSTM follows the seasonal pattern well but smooths out spikes.** In the plots, the predicted curve tracks the seasonal shape and the general day-to-day level. It does not reach the sudden warm nights (for example 20–22 °C peaks in January and December) or the sudden cold drops. The mean error is **+0.37 °C**, meaning the model slightly under-predicts on average, mostly because it misses the warm spikes. About **64%** of days are predicted within ±2 °C.

4. **Why it still makes errors:** sudden changes are caused by weather fronts, cloud cover and wind. None of these appear in a temperature-only history, so they are not predictable from this single input feature. This sets a ceiling on what any univariate model can achieve.

5. **Recursive multi-day forecasts drift toward the mean.** When the model's own predictions are fed back as input, the 7-day forecast becomes flat (about 12.6–12.9 °C). One-step-ahead prediction is reliable. Forecasts several days ahead need a different setup.

### Possible improvements

* Add more weather variables: humidity, pressure, wind, cloud cover (multivariate LSTM).
* Add calendar features such as `sin/cos(day_of_year)` to give the model the season explicitly.
* Try longer look-back windows, stacked or bidirectional LSTM layers, or a GRU.
* Train a model that outputs the next 7 days at once (direct multi-step) instead of recursive forecasting.
* Tune hyperparameters (units, dropout, learning rate, window length) with cross-validation over time (walk-forward validation).

---

## 5. Coding

The full, runnable code is in [`RNN_LSTM_Temperature_Forecasting.ipynb`](RNN_LSTM_Temperature_Forecasting.ipynb). The key parts are shown below.

### 5.1 Load the data

```python
import pandas as pd

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
df = pd.read_csv(URL, parse_dates=["Date"], index_col="Date")
df.columns = ["Temp"]
df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
```

### 5.2 Chronological split, scaling and sliding windows

```python
import numpy as np
from sklearn.preprocessing import MinMaxScaler

series = df["Temp"].interpolate().values.reshape(-1, 1)
dates = df.index
train_end = np.searchsorted(dates, pd.Timestamp("1989-01-01"))
val_end   = np.searchsorted(dates, pd.Timestamp("1990-01-01"))

scaler = MinMaxScaler().fit(series[:train_end])   # fit on training data only
scaled = scaler.transform(series)

LOOKBACK = 30
def make_windows(data, start, end, lookback=LOOKBACK):
    X, y = [], []
    for t in range(max(start, lookback), end):
        X.append(data[t - lookback:t])   # previous 30 days
        y.append(data[t])                # next day
    return np.array(X), np.array(y)

X_train, y_train = make_windows(scaled, 0, train_end)
X_val,   y_val   = make_windows(scaled, train_end, val_end)
X_test,  y_test  = make_windows(scaled, val_end, len(scaled))
```

### 5.3 Build and train SimpleRNN and LSTM

```python
from tensorflow import keras
from tensorflow.keras import layers

def build(cell):
    model = keras.Sequential([
        layers.Input(shape=(LOOKBACK, 1)),
        cell(64),                         # layers.SimpleRNN or layers.LSTM
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model

def train(model):
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                       restore_best_weights=True)
    return model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=100, batch_size=32, callbacks=[es], verbose=0)

rnn  = build(layers.SimpleRNN); hist_rnn  = train(rnn)
lstm = build(layers.LSTM);      hist_lstm = train(lstm)
```

### 5.4 Evaluate against baselines

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

inv = lambda a: scaler.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()
y_true = inv(y_test)

def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": np.sqrt(mean_squared_error(y, p)),
            "R2": r2_score(y, p)}

results = {
    "Persistence": metrics(y_true, inv(X_test[:, -1, 0])),
    "30-day mean": metrics(y_true, inv(X_test[:, :, 0].mean(axis=1))),
    "SimpleRNN":   metrics(y_true, inv(rnn.predict(X_test, verbose=0))),
    "LSTM":        metrics(y_true, inv(lstm.predict(X_test, verbose=0))),
}
print(pd.DataFrame(results).T.round(3))
```

### 5.5 Forecast the next 7 days (recursive)

```python
window = scaled[-LOOKBACK:].copy()
future = []
for _ in range(7):
    nxt = lstm.predict(window.reshape(1, LOOKBACK, 1), verbose=0)[0, 0]
    future.append(nxt)
    window = np.vstack([window[1:], [[nxt]]])   # slide the window forward
print(inv(future).round(2))
```

---

## 6. Repository Structure and How to Run

```
.
├── README.md                                  # this documentation
├── RNN_LSTM_Temperature_Forecasting.ipynb     # full notebook (with outputs)
├── requirements.txt                           # library versions for local runs
├── results.csv                                # final test metrics
└── images/
    ├── eda.png
    ├── loss.png
    ├── predictions.png
    └── errors.png
```

### Run in Google Colab (recommended)

1. Click the **Open in Colab** badge at the top, or open <https://colab.research.google.com> → *File → Upload notebook* and choose the `.ipynb` file.
2. Select *Runtime → Run all*. The dataset is downloaded automatically. Training takes about 1–2 minutes on CPU.

### Run locally

```bash
pip install -r requirements.txt
jupyter notebook RNN_LSTM_Temperature_Forecasting.ipynb
```

> Exact numbers can differ slightly between machines and TensorFlow versions, even with a fixed seed, because of non-deterministic floating-point operations. The overall ranking (LSTM ≈ SimpleRNN > baselines) stays the same.

---

## 7. References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10: Sequence Modeling: Recurrent and Recursive Nets. MIT Press.
3. Brownlee, J. Time-series datasets repository: <https://github.com/jbrownlee/Datasets>
4. Australian Bureau of Meteorology: <http://www.bom.gov.au/climate/data/>
5. Keras documentation: LSTM layer, <https://keras.io/api/layers/recurrent_layers/lstm/>
