# SkyPrice - Flight Fare Predictor

A machine learning-powered Streamlit web application that predicts flight ticket prices based on various flight parameters.

## Features

- Interactive flight price prediction
- Real-time data visualization
- Multiple ML models comparison
- User-friendly interface with modern styling

## Installation

### Prerequisites
- Python 3.11+
- pip or conda

### Local Setup

1. Clone the repository
```bash
git clone <your-repo-url>
cd 26-02-26
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the Streamlit app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## Deployment on Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Click "New app"
5. Select:
   - Repository: your-username/repo-name
   - Branch: main
   - File: app.py
6. Click "Deploy"

## Project Structure

```
.
├── app.py                          # Main Streamlit application
├── ml.ipynb                        # ML model training notebook
├── flight_price_prediction_model.pkl  # Trained model
├── Data_Train.xlsx                 # Training dataset
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── .streamlit/config.toml          # Streamlit configuration
```

## Technologies Used

- **Streamlit** - Web framework
- **scikit-learn** - Machine learning
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **matplotlib/seaborn** - Visualization

## License

MIT
