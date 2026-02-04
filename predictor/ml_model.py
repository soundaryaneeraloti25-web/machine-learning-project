
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os
import io
import base64

# Global variable to store the trained model
model = None
feature_columns = None

def load_and_train_model():
    global model, feature_columns
    
    # Path to dataset
    # Assuming dataset is in the project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, 'gold_price_forecasting_dataset.csv')
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        return False

    df = pd.read_csv(dataset_path)
    
    # Preprocessing
    # Drop date column
    if 'date' in df.columns:
        df = df.drop(columns=['date'])
    
    # Drop columns with missing values
    df = df.dropna()
    
    # Select Features and Target
    # Target: close (or adj close, essentially same for gold usually, but prompt says Close)
    target = 'close'
    
    # We drop 'adj close' to avoid data leakage if it's too similar, and 'close' is target
    drop_cols = [target]
    if 'adj close' in df.columns:
        drop_cols.append('adj close')
        
    X = df.drop(columns=drop_cols)
    y = df[target]
    
    feature_columns = X.columns.tolist()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate (Optional log)
    # y_pred = model.predict(X_test)
    # print(f"Model trained. R2: {r2_score(y_test, y_pred)}")
    
    # Generate Plots
    generate_plots(df, X_test, y_test, model)
    
    return True

def generate_plots(df, X_test, y_test, model):
    static_img_dir = os.path.join(os.path.dirname(__file__), 'static', 'images')
    os.makedirs(static_img_dir, exist_ok=True)
    
    # 1. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(static_img_dir, 'heatmap.png'))
    plt.close()
    
    # 2. Predicted vs Actual
    y_pred = model.predict(X_test)
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted Gold Prices')
    plt.tight_layout()
    plt.savefig(os.path.join(static_img_dir, 'prediction_plot.png'))
    plt.close()

def predict_price(input_data):
    # input_data should be a dictionary or list matching feature_columns
    if model is None:
        load_and_train_model()
        
    # Convert input to dataframe
    input_df = pd.DataFrame([input_data], columns=feature_columns)
    prediction = model.predict(input_df)[0]
    return prediction

def get_feature_columns():
    if feature_columns is None:
        load_and_train_model()
    return feature_columns
