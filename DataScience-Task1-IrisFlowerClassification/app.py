
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import load_iris

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Iris AI | Classification",
    page_icon="🌸",
    layout="wide"
)


# -----------------------------
# LIGHT PREMIUM CSS
# -----------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #F5F7FC;
    color: #172033;
}

/* Remove top header background */
[data-testid="stHeader"] {
    background: transparent;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E5E9F2;
    min-width: 245px;
    max-width: 245px;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #24324A;
}

/* Sidebar heading */
[data-testid="stSidebar"] h1 {
    color: #5B4AE8 !important;
    font-size: 25px;
    font-weight: 800;
}

/* Navigation labels */
[data-testid="stSidebar"] label {
    color: #334155 !important;
    font-weight: 600;
}

/* Main headings */
h1, h2, h3 {
    color: #172033 !important;
    font-weight: 750;
}

/* Normal text */
p, li, label {
    color: #475569;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E5E9F2;
    box-shadow: 0 3px 12px rgba(30, 41, 59, 0.05);
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #5145CD !important;
    font-weight: 800;
}

/* Buttons */
.stButton > button {
    background: #5B4AE8;
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
    padding: 11px 22px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #4335BD;
    color: #FFFFFF !important;
    border: none;
}

/* Input fields */
.stNumberInput input {
    background: #FFFFFF;
    color: #172033;
    border-radius: 8px;
    border: 1px solid #D9DFEA;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #E5E9F2;
    border-radius: 10px;
    overflow: hidden;
}

/* Select boxes */
[data-baseweb="select"] {
    background: #FFFFFF;
}

/* Dividers */
hr {
    border-color: #E5E9F2;
}

/* Success messages */
[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# LOAD MODEL AND SCALER
# -----------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_iris_model.pkl")
    scaler = joblib.load("models/iris_scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# -----------------------------
# LOAD DATASET
# -----------------------------

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["Species"] = pd.Categorical.from_codes(
    iris.target,
    iris.target_names
)

species_names = list(iris.target_names)

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.title("🌸 Iris AI")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Predict Species",
        "Dataset Analytics",
        "Model Information"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Developed by Muhammad Sufyan Safdar")

# -----------------------------
# DASHBOARD
# -----------------------------

if page == "Dashboard":

    st.title("🌸 Iris Classification Dashboard")
    st.write("Intelligent flower species prediction using Machine Learning.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", "150")
    col2.metric("Flower Classes", "3")
    col3.metric("Features", "4")
    col4.metric("Model Accuracy", "93.33%")

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        counts = df["Species"].value_counts().reset_index()
        counts.columns = ["Species", "Count"]

        fig = px.pie(
            counts,
            names="Species",
            values="Count",
            hole=0.55,
            title="Species Distribution",
            color_discrete_sequence=["#8b5cf6", "#38bdf8", "#f472b6"]
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            df,
            x="petal length (cm)",
            y="petal width (cm)",
            color="Species",
            title="Petal Measurements",
            color_discrete_sequence=["#8b5cf6", "#38bdf8", "#f472b6"]
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info("Navigate to Predict Species to classify a new flower.")

# -----------------------------
# PREDICTION PAGE
# -----------------------------

elif page == "Predict Species":

    st.title("🔍 Flower Prediction")
    st.write("Enter the flower measurements below.")

    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.number_input(
            "Sepal Length (cm)", 0.0, 10.0, 5.1
        )

        sepal_width = st.number_input(
            "Sepal Width (cm)", 0.0, 10.0, 3.5
        )

    with col2:
        petal_length = st.number_input(
            "Petal Length (cm)", 0.0, 10.0, 1.4
        )

        petal_width = st.number_input(
            "Petal Width (cm)", 0.0, 10.0, 0.2
        )

    if st.button("Predict Flower Species"):

        input_data = pd.DataFrame(
            [[
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]],
            columns=iris.feature_names
        )

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(scaled_data)[0]
        probabilities = model.predict_proba(scaled_data)[0]

        st.success(f"Predicted Species: {prediction.title()}")

        st.subheader("Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Species": [str(c).title() for c in model.classes_],
            "Probability": probabilities
        })

        fig = px.bar(
            probability_df,
            x="Species",
            y="Probability",
            color="Species",
            text=probability_df["Probability"].map(
                lambda x: f"{x:.1%}"
            ),
            title="Estimated Class Probabilities",
            color_discrete_sequence=["#8b5cf6", "#38bdf8", "#f472b6"]
        )

        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Probabilities are model estimates, not guarantees of correctness."
        )

# -----------------------------
# DATASET ANALYTICS
# -----------------------------

elif page == "Dataset Analytics":

    st.title("📊 Dataset Analytics")

    st.write("Explore the Iris dataset used to train the classifier.")

    st.dataframe(df, use_container_width=True)

    st.subheader("Feature Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Feature Relationships")

    numeric_df = df.select_dtypes(include="number")

    fig = px.imshow(
        numeric_df.corr(),
        text_auto=".2f",
        color_continuous_scale="Purples",
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# MODEL INFORMATION
# -----------------------------

elif page == "Model Information":

    st.title("🤖 Model Information")

    st.metric("Selected Model", "Logistic Regression")
    st.metric("Test Accuracy", "93.33%")

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib and Seaborn
    - Plotly
    - Streamlit
    - Joblib
    """)

    st.subheader("Classification Details")

    st.write("""
    This project classifies Iris flowers into three species:
    Setosa, Versicolor and Virginica.

    Four flower measurements are used as model features.
    The selected Logistic Regression model achieved 93.33%
    accuracy on the held-out test dataset.
    
    """)



st.subheader("Developed by Muhammad Sufyan Safdar | University of Swabi BSDS (2026-30)")

st.write( 
    """
    Email:sufyan202526@gmail.com `Thanks Oasis Infobites for providing me this opportunity to work on this project.`
    """
    )