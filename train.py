import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

from data_loader import fetch_stock_data
from preprocessing import DataPreprocessor
from model import build_ann_model


def train_and_evaluate(
    ticker="NVDA",
    window_size=60,
    epochs=50,
    batch_size=32
):
    print("="*50)
    print(f"🚀 Karan's Stock Price Predictor 🚀")
    print(f"Training model for ticker: {ticker}")
    print("="*50)

    # Load data
    df = fetch_stock_data(ticker)
    data = df.values

    # Preprocess
    preprocessor = DataPreprocessor()
    scaled_data = preprocessor.fit_transform(data)
    X, y = preprocessor.create_sequences(scaled_data, window_size)

    # Train-test split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Build model
    model = build_ann_model(window_size, X.shape[2])

    # Train
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1
    )

    # Predict
    preds_scaled = model.predict(X_test)

    # Convert back to real prices
    y_actual = [preprocessor.inverse_close_price(v) for v in y_test]
    y_pred = [preprocessor.inverse_close_price(v[0]) for v in preds_scaled]

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    mape = mean_absolute_percentage_error(y_actual, y_pred)
    
    # Save Model
    model_filename = f"{ticker}_ann_model.keras"
    model.save(model_filename)
    print(f"✅ Model saved as {model_filename}")

    return model, preprocessor, y_actual, y_pred, rmse, mape


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Karan's Stock Price Prediction")
    parser.add_argument("--ticker", type=str, default="NVDA", help="Stock ticker symbol (e.g., AAPL, TSLA)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--window", type=int, default=60, help="Window size for sequence data")
    args = parser.parse_args()

    model, preprocessor, y_actual, y_pred, rmse, mape = train_and_evaluate(
        ticker=args.ticker,
        epochs=args.epochs,
        window_size=args.window
    )
    
    print("-" * 30)
    print(f"📊 Evaluation Metrics for {args.ticker}:")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.4f}")
    print("-" * 30)

    # Plot results
    plt.figure(figsize=(14, 5))
    plt.plot(y_actual, color='blue', label=f'Actual {args.ticker} Stock Price')
    plt.plot(y_pred, color='red', label=f'Predicted {args.ticker} Stock Price')
    plt.title(f"{args.ticker} Stock Price Prediction (Karan's Project)")
    plt.xlabel('Time')
    plt.ylabel(f'{args.ticker} Stock Price')
    plt.legend()
    plt.grid(True)
    plot_filename = f"{args.ticker}_prediction_plot.png"
    plt.savefig(plot_filename)
    print(f"📈 Prediction plot saved as {plot_filename}")
    # plt.show() # Uncomment if you want interactive display