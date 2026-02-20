# Financial Time Series Forecasting with LSTM

A deep learning approach to financial time series forecasting using **LSTM (Long Short-Term Memory)** neural networks built with **PyTorch**. This project predicts multi-target financial outcomes by leveraging engineered features, lag variables, and a custom R² loss function.

---

## 📌 Overview

This project tackles the problem of forecasting financial time series data at scale. It processes over **22 million samples** with **141 features** (after feature engineering) and trains an LSTM-based model to predict two target variables simultaneously.

### Key Highlights

- **Model Architecture**: 2-layer LSTM with 128 hidden units, dropout regularization, and LeakyReLU activation
- **Custom Loss Function**: Weighted R² (coefficient of determination) loss for regression evaluation
- **Feature Engineering**: Lag features derived from previous day targets, one-hot encoding of categorical variables
- **Scale**: Trained on ~17.7M samples, validated on ~4.4M samples
- **Framework**: PyTorch with CUDA/GPU acceleration support

---

## 🏗️ Architecture

```
Input (141 features)
    │
    ▼
LSTM Layer 1 (128 hidden units, dropout=0.2)
    │
    ▼
LSTM Layer 2 (128 hidden units, dropout=0.2)
    │
    ▼
Fully Connected Layer (128 → 2)
    │
    ▼
LeakyReLU (negative_slope=0.01)
    │
    ▼
Output (2 targets)
```

---

## 📂 Project Structure

```
financial-time-series-forecasting/
├── time-series forecasting.ipynb   # Main notebook with full pipeline
├── README.md                       # Project documentation
└── .gitignore                      # Git ignore rules
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/financial-time-series-forecasting.git
   cd financial-time-series-forecasting
   ```

2. **Install dependencies**
   ```bash
   pip install numpy polars pandas torch matplotlib
   ```

3. **Prepare the dataset**

   The notebook expects parquet files in the format `train_0.parquet` through `train_11.parquet`. Update the data path in the notebook to point to your dataset location.

4. **Run the notebook**
   ```bash
   jupyter notebook "time-series forecasting.ipynb"
   ```

---

## 🔧 Pipeline

| Step | Description |
|------|-------------|
| **Data Loading** | Loads 12 parquet files and concatenates them using Polars |
| **Lag Features** | Creates lagged target variables (1-day shift) per symbol |
| **Encoding** | One-hot encodes categorical features (`feature_09`, `feature_10`, `feature_11`) |
| **Train/Test Split** | 80/20 chronological split |
| **Tensor Conversion** | Converts Polars DataFrames to PyTorch tensors |
| **Training** | 50 epochs, batch size 10,000, Adam optimizer (lr=0.001), gradient clipping |
| **Evaluation** | Weighted R² metric on held-out test set |

---

## 📊 Results

The model trains for 50 epochs with the following loss progression:

- **Epoch 1**: Train Loss = 0.9999, Test Loss = 0.9999
- **Epoch 25**: Train Loss = 0.9826, Test Loss = 0.9879
- **Epoch 50**: Train Loss = 0.9784, Test Loss = 0.9889

> The loss represents `1 - R²`, so lower values indicate better predictions.

---

## ⚙️ Hyperparameters

| Parameter | Value |
|-----------|-------|
| Hidden Size | 128 |
| LSTM Layers | 2 |
| Dropout | 0.2 |
| Learning Rate | 0.001 |
| Batch Size | 10,000 |
| Epochs | 50 |
| Optimizer | Adam |
| Gradient Clip Norm | 5.0 |
| Weight Initialization | Xavier Uniform |

---

## 🛠️ Technologies Used

- **[PyTorch](https://pytorch.org/)** — Deep learning framework
- **[Polars](https://pola.rs/)** — Fast DataFrame library for data loading and preprocessing
- **[Pandas](https://pandas.pydata.org/)** — Data manipulation
- **[NumPy](https://numpy.org/)** — Numerical computing
- **[Matplotlib](https://matplotlib.org/)** — Visualization

---

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a pull request.
