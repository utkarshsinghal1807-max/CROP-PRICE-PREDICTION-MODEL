# 🌾 Indian Crop Price Forecasting System

An intelligent crop price forecasting system designed for Indian farmers using LSTM neural networks and weather data integration.

## 🚀 Features

- **Multi-Source Data Integration**: Supports sample data, government APIs, and file uploads
- **Weather-Based Forecasting**: Integrates temperature and humidity data for accurate predictions
- **7-Day Price Forecasting**: Predicts crop prices for the next week with daily percentage changes
- **Interactive Visualizations**: Beautiful charts showing historical and forecasted prices
- **Multiple Crop Support**: Works with 20+ major Indian crops
- **Regional Weather Integration**: Fetches real-time weather data for selected regions
- **Flexible Data Input**: Upload your own price data or weather data separately

## 📊 Supported Crops

Wheat, Rice, Maize, Jowar, Bajra, Barley, Gram, Tur, Moong, Urad, Mustard, Groundnut, Sunflower, Cotton, Jute, Sugarcane, Soybean, Potato, Onion, Tomato, Turmeric

## 🛠 Technical Stack

- **Frontend**: Streamlit
- **Machine Learning**: TensorFlow/Keras LSTM
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Weather API**: OpenWeatherMap
- **Government Data**: data.gov.in API

## 📁 Project Structure

```
jindgi ka safar/
├── app.py                 # Main Streamlit application
├── train_model.py         # LSTM model training script
├── requirements.txt       # Python dependencies
├── data.csv              # Default price data
├── data/                 # Crop-specific data files
│   ├── cotton.csv
│   ├── rice.csv
│   ├── soybean.csv
│   ├── sugarcane.csv
│   └── wheat.csv
├── model.keras           # Trained LSTM model
├── scaler.pkl           # Price normalization scaler
└── README.md            # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (First Time)
```bash
python train_model.py
```

### 3. Run the Application
```bash
streamlit run app.py
```

### 4. Access the Application
Open your browser and go to: `http://localhost:8502`

## 📊 Data Input Options

### Option 1: Sample Data
- Uses built-in sample data for quick testing
- Automatically generates realistic price patterns

### Option 2: Government API
- Fetches real mandi prices from data.gov.in
- Requires API key (provided by default)

### Option 3: Upload Price Data
**Format**: CSV with `Date,Price` columns
```csv
Date,Price
2024-01-01,2500
2024-01-02,2550
2024-01-03,2480
```

### Option 4: Upload Weather Data
**Format**: CSV with `DateTime,Temperature,Humidity` columns
```csv
DateTime,Temperature,Humidity
2024-01-01 10:00,25.5,65
2024-01-01 14:00,28.2,58
2024-01-01 18:00,24.1,72
```

## 🎯 How to Use

1. **Select Region**: Choose your state from the dropdown
2. **Select Crop**: Pick the crop you want to analyze
3. **Choose Data Source**: Pick from sample data, API, or file upload
4. **Configure Weather**: Enable weather features if desired
5. **Generate Forecast**: Click to get 7-day price predictions
6. **View Results**: Analyze charts, tables, and summary statistics

## 📈 Output Features

- **Historical Price Chart**: Visual representation of past prices
- **7-Day Forecast Table**: Daily prices with percentage changes
- **Forecast Chart**: Combined historical and predicted prices
- **Summary Statistics**: Average, highest, and lowest forecast prices
- **Price Trend Analysis**: Increasing, decreasing, or stable trends
- **Weather Integration**: Weather-adjusted forecasts when enabled

## 🔧 Model Details

- **Algorithm**: LSTM (Long Short-Term Memory) Neural Network
- **Window Size**: 60 days of historical data
- **Forecast Period**: 7 days
- **Normalization**: MinMaxScaler (0-1 range)
- **Training**: 80/20 train-test split with early stopping

## 🌦 Weather Integration

The system can incorporate weather data to improve forecast accuracy:
- **Temperature Effects**: Extreme temperatures affect crop yields
- **Humidity Impact**: Moisture levels influence storage and quality
- **Seasonal Adjustments**: Weather patterns affect seasonal price cycles

## 📊 Price Units

All prices are displayed in **₹ per quintal** (100 kg) for standardization across different crops and markets.

## 🔐 API Keys

Default API keys are provided for testing:
- **data.gov.in**: `579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b`
- **OpenWeatherMap**: `5ababa2d07e3b2471b49646c3e5a310b`

*Note: Replace with your own keys for production use*

## 🐛 Troubleshooting

### Model Training Issues
- Ensure TensorFlow is properly installed
- Check that data files exist and are readable
- Verify sufficient historical data (minimum 60 days)

### Data Upload Issues
- Verify CSV format matches requirements
- Ensure dates are in YYYY-MM-DD format
- Check for missing values in price column

### Forecast Issues
- Ensure model is trained with sufficient data
- Check weather API connectivity if using weather features
- Verify price data is in per-quintal units

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the error messages in the terminal
3. Ensure all dependencies are installed correctly

---

**Made with ❤️ for Indian Farmers**