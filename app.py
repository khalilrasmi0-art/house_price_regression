import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

# Set page configuration
st.set_page_config(
    page_title="House Price Regression Analysis",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply premium styling using custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .reportview-container {
        background: #f8f9fa;
    }
    h1, h2, h3 {
        color: #1e293b;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    .stButton>button {
        background-color: #4f46e5;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #4338ca;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    }
    .card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏠 House Price Regression & Analysis App")
st.markdown("An interactive platform to analyze features, preprocess data, train multiple regression models, and predict house prices.")

# 1. Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("20.house_price_regression_dataset.csv")
    return df

df = load_data()

st.header("1. Dataset Overview")
col1, col2 = st.columns([2, 3])
with col1:
    st.dataframe(df, use_container_width=True)
with col2:
    st.write("**Dataset Shape:**", df.shape)
    st.write("**Data Description:**")
    st.dataframe(df.describe(), use_container_width=True)

# Features & Target definition
features = ["Area_sqft", "Bedrooms", "Bathrooms", "House_Age", "Distance_KM"]
target = "House_Price"

st.header("2. Individual Feature Analysis (Seaborn)")
st.markdown("Analyzing feature distributions and checking for skewness. If skewness is high ($|skew| > 0.5$), the feature is preprocessed using a **Power Transformer** followed by **Standard Scaler**. Otherwise, it uses **Standard Scaler** directly.")

# Calculate skewness and determine preprocessors
skewness_dict = {}
preprocessors = {}
processed_features = pd.DataFrame(index=df.index)

for col in features:
    skew_val = skew(df[col])
    skewness_dict[col] = skew_val
    is_skewed = abs(skew_val) > 0.5
    
    # Preprocess
    val_reshaped = df[col].values.reshape(-1, 1)
    if is_skewed:
        pt = PowerTransformer(method='yeo-johnson')
        ss = StandardScaler()
        transformed = ss.fit_transform(pt.fit_transform(val_reshaped))
        preprocessors[col] = (pt, ss, True)
    else:
        ss = StandardScaler()
        transformed = ss.fit_transform(val_reshaped)
        preprocessors[col] = (None, ss, False)
    processed_features[col] = transformed.flatten()

# Display feature distribution plots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, col in enumerate(features):
    sns.histplot(df[col], kde=True, ax=axes[i], color="#4f46e5")
    axes[i].set_title(f"{col} (Skew: {skewness_dict[col]:.3f})")
    # Add info text box
    info_text = "Skewed -> PT + SS" if abs(skewness_dict[col]) > 0.5 else "Not Skewed -> SS Only"
    axes[i].text(0.95, 0.95, info_text, transform=axes[i].transAxes, fontsize=10,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Remove the empty 6th subplot
fig.delaxes(axes[5])
plt.tight_layout()
st.pyplot(fig)

# Show correlation
st.header("3. Correlation Analysis")
corr_matrix = df.corr()
col_corr1, col_corr2 = st.columns([3, 2])
with col_corr1:
    fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".3f", ax=ax_corr)
    st.pyplot(fig_corr)
with col_corr2:
    st.write("**Correlation with Target Variable (House_Price):**")
    corr_with_target = corr_matrix[[target]].sort_values(by=target, ascending=False)
    st.dataframe(corr_with_target)

# Preprocess Target Variable
st.header("4. Model Building & Evaluation")
target_scaler = StandardScaler()
y_scaled = target_scaler.fit_transform(df[[target]].values).flatten()
X_processed = processed_features.values

# Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X_processed, y_scaled, test_size=0.2, random_state=42)

# Models dictionary
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(alpha=0.01),
    "ElasticNet": ElasticNet(alpha=0.01),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "Extra Trees": ExtraTreesRegressor(random_state=42),
    "SVR (Support Vector Regressor)": SVR(),
    "K-Neighbors Regressor": KNeighborsRegressor()
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred_scaled = model.predict(X_test)
    
    # Inverse transform to calculate RMSE in original scale (House Price)
    y_pred_original = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    
    rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
    results.append({"Model": name, "RMSE (Original Scale)": round(rmse, 2)})

results_df = pd.DataFrame(results).sort_values(by="RMSE (Original Scale)")

st.write("### Model Performance Comparison (Test Split: 20%)")
st.table(results_df)

best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
st.success(f"🏆 Best Model: **{best_model_name}** with RMSE of **{results_df.iloc[0]['RMSE (Original Scale)']}**")

# Interactive Prediction UI
st.header("5. Interactive Prediction")
st.markdown("Adjust the features below to predict the price of a house using the best model or any other trained model.")

pred_col1, pred_col2 = st.columns([1, 1])

with pred_col1:
    selected_model_name = st.selectbox("Select Model for Prediction", list(models.keys()), index=list(models.keys()).index(best_model_name))
    
    # Inputs
    input_area = st.number_input("Area (sqft)", min_value=int(df["Area_sqft"].min()), max_value=int(df["Area_sqft"].max()*2), value=int(df["Area_sqft"].mean()))
    input_bedrooms = st.slider("Bedrooms", min_value=int(df["Bedrooms"].min()), max_value=int(df["Bedrooms"].max()*2), value=int(df["Bedrooms"].mean()))
    input_bathrooms = st.slider("Bathrooms", min_value=int(df["Bathrooms"].min()), max_value=int(df["Bathrooms"].max()*2), value=int(df["Bathrooms"].mean()))
    input_age = st.number_input("House Age (Years)", min_value=0, max_value=100, value=int(df["House_Age"].mean()))
    input_distance = st.number_input("Distance to City Center (KM)", min_value=0.0, max_value=100.0, value=float(df["Distance_KM"].mean()))
    
    predict_clicked = st.button("🔮 Predict House Price")

# Preprocess the input fields using the exact same transforms
input_dict = {
    "Area_sqft": input_area,
    "Bedrooms": input_bedrooms,
    "Bathrooms": input_bathrooms,
    "House_Age": input_age,
    "Distance_KM": input_distance
}

input_processed_list = []
for col in features:
    val = np.array([[input_dict[col]]])
    pt, ss, is_skewed = preprocessors[col]
    if is_skewed:
        transformed_val = ss.transform(pt.transform(val))
    else:
        transformed_val = ss.transform(val)
    input_processed_list.append(transformed_val[0, 0])

input_array = np.array([input_processed_list])

# Predict
model_to_use = models[selected_model_name]
pred_scaled = model_to_use.predict(input_array)
pred_original = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]

with pred_col2:
    st.markdown("### Prediction Result")
    if predict_clicked:
        st.success("Prediction calculated successfully!")
        st.metric(label=f"Predicted House Price ({selected_model_name})", value=f"${pred_original:,.2f}")
    else:
        st.info("Adjust the inputs on the left and click the **Predict House Price** button to see the prediction result.")
    st.markdown("---")
    st.info("Note: The inputs are preprocessed according to their skewness properties determined during model training, and the target variable is transformed back to its original dollar scale.")
