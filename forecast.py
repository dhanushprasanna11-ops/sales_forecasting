import pandas as pd
import numpy as np
import warnings
import sys
import argparse

warnings.filterwarnings('ignore')

def load_and_preprocess(file_path, date_col, value_col):
    print(f"Loading data from '{file_path}'...")
    try:
        df = pd.read_csv(file_path)
        if date_col not in df.columns or value_col not in df.columns:
            raise ValueError(f"Required columns '{date_col}' and '{value_col}' not found in the CSV. Available columns: {df.columns.tolist()}")
            
        df = df[[date_col, value_col]]
    except Exception as e:
        raise ValueError(f"Error reading CSV: {e}")
        
    print("Pre-processing data...")
    # Handle missing values by dropping them
    df.dropna(subset=[date_col, value_col], inplace=True)
    
    # Convert date to datetime
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Aggregate to daily total
    daily_sales = df.groupby(date_col)[value_col].sum().reset_index()
    
    # Set date as index
    daily_sales.set_index(date_col, inplace=True)
    
    # Ensure regular daily frequency
    # missing days filled with 0.0 sales
    daily_sales = daily_sales.resample('D').sum()
    daily_sales.fillna(0, inplace=True)
    
    return daily_sales[value_col]

def train_and_evaluate(series, train_size=0.8):
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        from sklearn.metrics import mean_absolute_percentage_error
    except ImportError as e:
        raise ImportError(f"Missing required library: {e}. Please install 'statsmodels' and 'scikit-learn'.")
        
    train_len = int(len(series) * train_size)
    train, test = series[:train_len], series[train_len:]
    
    metrics = {}
    forecasts = {}
    
    print(f"Training on {len(train)} days, testing on {len(test)} days.")

    # 1. ARIMA
    print("Training ARIMA...")
    try:
        # ARIMA(p,d,q) - using some simple parameters
        arima_model = ARIMA(train, order=(5, 1, 0))
        arima_fit = arima_model.fit()
        arima_forecast = arima_fit.forecast(steps=len(test))
        mape_arima = mean_absolute_percentage_error(test, arima_forecast)
        metrics['ARIMA'] = mape_arima
        forecasts['ARIMA'] = arima_forecast
        print(f"  -> ARIMA MAPE: {mape_arima:.4f}")
    except Exception as e:
        print(f"  -> ARIMA failed: {e}")
        metrics['ARIMA'] = float('inf')

    # 2. SARIMA
    print("Training SARIMA...")
    try:
        # Assuming weekly seasonality (s=7)
        sarima_model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
        sarima_fit = sarima_model.fit(disp=False)
        sarima_forecast = sarima_fit.forecast(steps=len(test))
        mape_sarima = mean_absolute_percentage_error(test, sarima_forecast)
        metrics['SARIMA'] = mape_sarima
        forecasts['SARIMA'] = sarima_forecast
        print(f"  -> SARIMA MAPE: {mape_sarima:.4f}")
    except Exception as e:
        print(f"  -> SARIMA failed: {e}")
        metrics['SARIMA'] = float('inf')

    # 3. Exponential Smoothing
    print("Training Exponential Smoothing...")
    try:
        es_model = ExponentialSmoothing(train, seasonal='add', seasonal_periods=7, trend='add')
        es_fit = es_model.fit()
        es_forecast = es_fit.forecast(steps=len(test))
        mape_es = mean_absolute_percentage_error(test, es_forecast)
        metrics['Exponential Smoothing'] = mape_es
        forecasts['Exponential Smoothing'] = es_forecast
        print(f"  -> Exp. Smoothing MAPE: {mape_es:.4f}")
    except Exception as e:
        print(f"  -> Exponential Smoothing failed: {e}")
        metrics['Exponential Smoothing'] = float('inf')

    return metrics, forecasts, test

def main():
    parser = argparse.ArgumentParser(description="Time Series Forecasting on generic CSV data.")
    parser.add_argument("file_path", help="Path to the CSV file")
    parser.add_argument("--date_col", default="date", help="Name of the date column (default: 'date')")
    parser.add_argument("--value_col", default="sum_total", help="Name of the value column to forecast (default: 'sum_total')")
    args = parser.parse_args()

    file_path = args.file_path
    date_col = args.date_col
    value_col = args.value_col
    
    try:
        # Step 1: Data Pre-processing
        series = load_and_preprocess(file_path, date_col, value_col)
        print(f"\nData ready. Total dates available: {len(series)}")
        
        # Step 2: Time-Series Forecasting
        metrics, forecasts, test = train_and_evaluate(series)
        
        if not metrics:
            print("No models trained successfully.")
            return

        # Step 3: Evaluation Metrics
        print("\n=== Evaluation Metrics (MAPE) ===")
        for model_name, mape in metrics.items():
            if mape != float('inf'):
                print(f"{model_name:<25}: {mape:.4f}")
            else:
                print(f"{model_name:<25}: Failed")
                
        # Finding the optimal model by lowest error
        valid_metrics = {k: v for k, v in metrics.items() if v != float('inf')}
        if valid_metrics:
            best_model = min(valid_metrics, key=valid_metrics.get)
            print(f"\n=> Best Model: {best_model} with lowest MAPE = {valid_metrics[best_model]:.4f}")
            
            # Step 4: Displaying the output configuration
            print(f"\n=== Best Model Forecast Output: {best_model} (First 5 Days) ===")
            comparison = pd.DataFrame({
                'Actual': test.values,
                'Forecast': forecasts[best_model].values
            }, index=test.index)
            
            # Print the top 5
            print(comparison.head(5).to_string())
            
            # Generate the plot
            try:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(12, 6))
                
                # Plot the last 100 days of training data to provide context
                train_history = series.loc[:test.index[0]][-100:]
                plt.plot(train_history.index, train_history.values, label='Historical Data', color='gray')
                
                # Plot Actual Test Data
                plt.plot(test.index, test.values, label='Actual Values (Test)', color='blue')
                
                # Plot Forecast Data
                plt.plot(test.index, forecasts[best_model].values, label=f'Forecast ({best_model})', color='red', linestyle='dashed')
                
                plt.title(f'Forecast using {best_model} vs Actuals')
                plt.xlabel(date_col)
                plt.ylabel(value_col)
                plt.legend()
                plt.grid(True)
                
                output_plot = 'forecast_plot.png'
                plt.savefig(output_plot)
                print(f"\n=> Forecast graph saved to '{output_plot}'.")
            except ImportError:
                print("\n=> 'matplotlib' is missing so the plot was not generated. Please run 'pip install matplotlib'.")
        else:
            print("All models failed.")
            
    except FileNotFoundError:
        print(f"File not found please verify path: {file_path}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
