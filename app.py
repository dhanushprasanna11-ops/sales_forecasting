import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from forecast import load_and_preprocess, train_and_evaluate

st.set_page_config(page_title="Sales Forecasting Data App", layout="wide")

st.title("📈 Time-Series Sales Forecasting App")
st.write("Upload your dataset to visualize historical trends and forecast future values using multiple mathematical models.")

st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload your sales CSV data", type=['csv'])

date_col = st.sidebar.text_input("Date Column Name", value="date")
value_col = st.sidebar.text_input("Value Column Name", value="sum_total")

if uploaded_file is not None:
    if st.sidebar.button("Train Models & Forecast"):
        with st.spinner('Loading and pre-processing data...'):
            try:
                # pandas read_csv accepts a file-like object directly outputted by Streamlit
                series = load_and_preprocess(uploaded_file, date_col, value_col)
                st.success(f"Data ready. Total dates available: {len(series)}")
                
                with st.spinner('Training models (this may take a minute)...'):
                    metrics, forecasts, test = train_and_evaluate(series)
                    
                    if not metrics:
                        st.error("No models trained successfully.")
                    else:
                        st.subheader("Evaluation Metrics (MAPE)")
                        st.write("Mean Absolute Percentage Error (MAPE). Lower is better.")
                        metrics_df = pd.DataFrame(list(metrics.items()), columns=['Model', 'MAPE'])
                        st.dataframe(metrics_df, hide_index=True)
                        
                        valid_metrics = {k: v for k, v in metrics.items() if v != float('inf')}
                        if valid_metrics:
                            best_model = min(valid_metrics, key=valid_metrics.get)
                            st.success(f"Best Model: **{best_model}** with lowest MAPE = {valid_metrics[best_model]:.4f}")
                            
                            col1, col2 = st.columns([1, 2])
                            
                            with col1:
                                st.subheader(f"Forecast Output: {best_model} (First 5 Days)")
                                comparison = pd.DataFrame({
                                    'Actual Sales': test.values,
                                    'Forecasted Sales': forecasts[best_model].values
                                }, index=test.index)
                                st.dataframe(comparison.head(5))
                            
                            with col2:
                                st.subheader("Forecast vs Actuals Plot")
                                fig, ax = plt.subplots(figsize=(10, 5))
                                
                                # Plot the last 100 days of training data to provide context
                                train_history = series.loc[:test.index[0]][-100:]
                                ax.plot(train_history.index, train_history.values, label='Historical Data', color='gray')
                                
                                # Plot Actual Test Data
                                ax.plot(test.index, test.values, label='Actual Values (Test)', color='blue')
                                
                                # Plot Forecast Data
                                ax.plot(test.index, forecasts[best_model].values, label=f'Forecast ({best_model})', color='red', linestyle='dashed')
                                
                                ax.set_title(f'Forecast using {best_model} vs Actuals')
                                ax.set_xlabel(date_col)
                                ax.set_ylabel(value_col)
                                ax.legend()
                                ax.grid(True)
                                
                                st.pyplot(fig)
                                
            except Exception as e:
                st.error(f"An error occurred: {e}")
else:
    st.info("Awaiting for CSV file to be uploaded in the sidebar.")
