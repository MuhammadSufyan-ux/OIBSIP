
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import re
import string
import html

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="SMS Shield | AI Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# DESIGN SYSTEM
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F7F9FC;
    color: #172033;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding: 2rem 3rem 3rem;
    max-width: 1550px;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E8EDF4;
}

[data-testid="stSidebar"] .block-container {
    padding: 2rem 1rem;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #172033;
    letter-spacing: -1px;
}

.brand span {
    color: #3977ED;
}

.eyebrow {
    font-size: 11px;
    color: #8290A5;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 12px;
}

.page-heading {
    font-size: 32px;
    font-weight: 800;
    color: #18243A;
    letter-spacing: -1.2px;
}

.page-subtitle {
    color: #8290A5;
    font-size: 14px;
    margin-top: 6px;
    margin-bottom: 28px;
}

.hero {
    background: linear-gradient(115deg, #173B78, #3977ED);
    border-radius: 22px;
    padding: 32px;
    color: white;
    margin-bottom: 27px;
    box-shadow: 0 12px 30px rgba(45, 103, 210, 0.13);
}

.hero h1 {
    color: white !important;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #DCE9FF;
    font-size: 14px;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,.15);
    padding: 7px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 15px;
}

.kpi {
    background: #FFFFFF;
    border: 1px solid #E9EEF5;
    border-radius: 17px;
    padding: 21px;
    min-height: 125px;
    box-shadow: 0 4px 15px rgba(31, 51, 80, .035);
}

.kpi-label {
    color: #8290A5;
    font-size: 12px;
    font-weight: 600;
}

.kpi-value {
    color: #18243A;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.kpi-note {
    color: #16A36A;
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #E9EEF5;
    border-radius: 18px;
    padding: 23px;
    box-shadow: 0 4px 15px rgba(31, 51, 80, .035);
}

.panel-title {
    font-size: 17px;
    font-weight: 700;
    color: #18243A;
}

.panel-description {
    color: #8290A5;
    font-size: 12px;
    margin-top: 5px;
    margin-bottom: 17px;
}

.result {
    border-radius: 20px;
    padding: 28px;
    margin-top: 15px;
}

.ham {
    background: #ECFDF4;
    border: 1px solid #B7EBD0;
}

.spam {
    background: #FFF1F2;
    border: 1px solid #F8C7CF;
}

.result-label {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.2px;
}

.result-heading {
    font-size: 29px;
    font-weight: 800;
    margin: 12px 0;
}

.result-copy {
    color: #65748B;
    font-size: 13px;
    line-height: 1.7;
}

.sms-preview {
    background: white;
    border: 1px solid #E5EAF1;
    border-radius: 13px;
    padding: 17px;
    margin-top: 20px;
    color: #34445B;
    overflow-wrap: anywhere;
    line-height: 1.7;
}

.stTextArea textarea {
    background: #FFFFFF !important;
    border: 1px solid #DCE4EF !important;
    border-radius: 13px !important;
    color: #172033 !important;
    font-size: 14px !important;
    padding: 15px !important;
}

.stButton button {
    background: #3475E8;
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 12px 18px;
    min-height: 45px;
}

.stButton button:hover {
    background: #205FCB;
    color: white;
    border: none;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E9EEF5;
    padding: 16px;
    border-radius: 14px;
}

div[data-testid="stSelectbox"] > div {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #98A5B7;
    font-size: 11px;
    padding: 30px 0 10px;
}

hr {
    border-color: #E9EEF5;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_models():
    model = joblib.load("spam_svm_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, tfidf = load_models()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

# ==================================================
# PREPROCESSING
# ==================================================

stop_words = {
    "i", "me", "my", "myself", "we", "our", "you",
    "your", "he", "she", "it", "they", "them",
    "the", "a", "an", "is", "are", "was", "were",
    "am", "be", "been", "being", "and", "or", "but",
    "if", "to", "of", "in", "on", "for", "with",
    "at", "by", "from", "as", "this", "that",
    "these", "those", "have", "has", "had", "do",
    "does", "did", "will", "would", "can", "could"
}

def clean_text(text):
    text = text.lower()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_stopwords(text):
    return " ".join(
        word for word in text.split()
        if word not in stop_words
    )

def predict_message(message):
    cleaned = clean_text(message)
    processed = remove_stopwords(cleaned)
    vector = tfidf.transform([processed])
    return model.predict(vector)[0]

# ==================================================
# DATA
# ==================================================

performance = pd.DataFrame({
    "Model": ["Naive Bayes", "Linear SVM"],
    "Accuracy": [97.68, 97.87],
    "Precision": [100.00, 96.58],
    "Recall": [81.68, 86.26],
    "F1-Score": [89.92, 91.13]
})

class_data = pd.DataFrame({
    "Type": ["Ham", "Spam"],
    "Messages": [4516, 653]
})

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">🛡️ SMS<span>Shield</span></div>',
        unsafe_allow_html=True
    )

    st.caption("AI-POWERED MESSAGE SECURITY")

    st.divider()

    st.markdown("##### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "SMS Detector",
            "Model Analytics"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("##### SYSTEM STATUS")

    st.success("● ML Model Online")

    st.caption("Classification Engine")
    st.markdown("**Linear Support Vector Machine**")

    st.caption("Vectorization")
    st.markdown("**TF-IDF**")

    st.divider()

    st.caption("DEVELOPED BY")
    st.markdown("**Muhammad Sufyan**")
    st.caption("University of Swabi · 2026–2030")

# ==================================================
# OVERVIEW
# ==================================================

if page == "Overview":

    st.markdown(
        '<div class="eyebrow">WORKSPACE / OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ MACHINE LEARNING INTELLIGENCE</div>
        <h1>Understand your messages.</h1>
        <p>
            Detect unwanted SMS messages with an intelligent
            machine learning classification system.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Performance at a glance")
    st.markdown(" ")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("MODEL ACCURACY", "97.87%", "Linear SVM"),
        ("SPAM PRECISION", "96.58%", "Spam class"),
        ("SPAM RECALL", "86.26%", "Spam class"),
        ("SPAM F1-SCORE", "91.13%", "Spam class")
    ]

    for col, item in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class="kpi">
                <div class="kpi-label">{item[0]}</div>
                <div class="kpi-value">{item[1]}</div>
                <div class="kpi-note">{item[2]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(" ")
    left, right = st.columns([1.4, 1])

    with left:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Model Performance</div>
            <div class="panel-description">
                Comparison of evaluated machine learning models
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig = go.Figure()

        colors = {
            "Accuracy": "#3475E8",
            "Precision": "#17A673",
            "Recall": "#F3A640",
            "F1-Score": "#8B70DC"
        }

        for metric, color in colors.items():
            fig.add_trace(go.Bar(
                name=metric,
                x=performance["Model"],
                y=performance[metric],
                marker_color=color
            ))

        fig.update_layout(
            barmode="group",
            height=340,
            template="plotly_white",
            margin=dict(l=15, r=15, t=20, b=15),
            yaxis=dict(title="Score (%)", range=[0, 110]),
            legend=dict(orientation="h", y=1.12),
            font=dict(family="Inter", color="#64748B")
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Dataset Composition</div>
            <div class="panel-description">
                SMS Collection distribution
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig = px.pie(
            class_data,
            names="Type",
            values="Messages",
            hole=0.72,
            color="Type",
            color_discrete_map={
                "Ham": "#3475E8",
                "Spam": "#F16B76"
            }
        )

        fig.update_layout(
            height=340,
            template="plotly_white",
            margin=dict(l=10, r=10, t=15, b=15),
            legend=dict(orientation="h", y=-0.1)
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=14
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown(" ")
    st.markdown("### Dataset summary")

    a, b, c = st.columns(3)

    a.metric("Total Messages", "5,169")
    b.metric("Legitimate SMS", "4,516")
    c.metric("Spam SMS", "653")

# ==================================================
# SMS DETECTOR
# ==================================================

elif page == "SMS Detector":

    st.markdown(
        '<div class="eyebrow">WORKSPACE / CLASSIFICATION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-heading">SMS Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">'
        'Analyze a message and identify whether it is Spam or Ham.'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">✉ Message Analyzer</div>
            <div class="panel-description">
                Enter or paste your SMS below.
            </div>
        </div>
        """, unsafe_allow_html=True)

        message = st.text_area(
            "SMS message",
            placeholder="Example: Congratulations! You have won a free prize...",
            height=210,
            label_visibility="collapsed",
            key="sms_input"
        )

        st.caption("Your message is analyzed using the trained SVM model.")

        if st.button("Analyze Message  →", use_container_width=True):

            if not message.strip():
                st.warning("Please enter an SMS message.")

            else:
                prediction = predict_message(message)

                st.session_state["prediction"] = prediction
                st.session_state["analyzed_message"] = message

        if st.button("Clear Analysis", use_container_width=True):
            st.session_state.pop("prediction", None)
            st.session_state.pop("analyzed_message", None)
            st.rerun()

    with right:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Classification Result</div>
            <div class="panel-description">
                Your analysis will appear here.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if "prediction" in st.session_state:

            prediction = st.session_state["prediction"]
            original = html.escape(
                st.session_state["analyzed_message"]
            )

            if prediction == "ham":

                st.markdown(f"""
                <div class="result ham">
                    <div class="result-label" style="color:#15965A">
                        ✓ CLASSIFICATION COMPLETE
                    </div>
                    <div class="result-heading" style="color:#137A49">
                        Legitimate SMS
                    </div>
                    <div class="result-copy">
                        The model classified this message as HAM.
                        It resembles a normal message.
                    </div>
                    <div class="sms-preview">
                        <b>Analyzed message</b><br><br>
                        {original}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="result spam">
                    <div class="result-label" style="color:#D23E50">
                        ⚠ CLASSIFICATION COMPLETE
                    </div>
                    <div class="result-heading" style="color:#BE3044">
                        Potential Spam
                    </div>
                    <div class="result-copy">
                        The model classified this message as SPAM.
                        Review it carefully before trusting it.
                    </div>
                    <div class="sms-preview">
                        <b>Analyzed message</b><br><br>
                        {original}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                "A machine-learning classification is not a guarantee "
                "of message safety."
            )

        else:

            st.markdown("""
            <div class="result" style="
                background:#F1F5FB;
                border:1px dashed #CBD5E1;
                text-align:center;
                padding:50px 20px;
            ">
                <div style="font-size:38px;">✦</div>
                <h3 style="color:#334155;">Ready to Analyze</h3>
                <p style="color:#8290A5;font-size:13px;">
                    Submit an SMS to see its classification result.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ==================================================
# MODEL ANALYTICS
# ==================================================

elif page == "Model Analytics":

    st.markdown(
        '<div class="eyebrow">WORKSPACE / MODEL ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-heading">Model Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">'
        'Explore and compare machine learning evaluation metrics.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Evaluation Results")

    st.dataframe(
        performance.style.format({
            "Accuracy": "{:.2f}%",
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1-Score": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    selected_metric = st.selectbox(
        "Choose evaluation metric",
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    )

    fig = px.bar(
        performance,
        x="Model",
        y=selected_metric,
        color="Model",
        text=selected_metric,
        color_discrete_sequence=["#3475E8", "#17A673"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        template="plotly_white",
        height=400,
        showlegend=False,
        yaxis=dict(
            title="Score (%)",
            range=[0, 110]
        ),
        margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Linear SVM achieved the highest accuracy and F1-score "
        "among the two evaluated models."
    )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    SMS SHIELD · MACHINE LEARNING PROJECT<br>
    Developed by Muhammad Sufyan · University of Swabi<br>
    OASIS INFOBYTE DATA SCIENCE INTERNSHIP
</div>
""", unsafe_allow_html=True)
