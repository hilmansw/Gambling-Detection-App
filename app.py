import streamlit as st
import pandas as pd
import re
import unicodedata
import joblib
from unidecode import unidecode
import nltk
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# NLTK
# ============================================================
nltk.download("punkt_tab")

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="Klasifikasi Komentar Judi Online",
    page_icon="🔍",
    layout="centered"
)

# ============================================================
# Load Model dan Preprocessing
# ============================================================
@st.cache_resource
def load_model():
    tfidf = joblib.load(
        "model/tfidf_vectorizer.pkl"
    )

    label_encoder = joblib.load(
        "model/label_encoder.pkl"
    )

    model = joblib.load(
        "model/svm_model.pkl"
    )

    return tfidf, label_encoder, model

tfidf, label_encoder, model = load_model()

# ============================================================
# Load Test Data
# ============================================================
@st.cache_data
def load_test_data():
    df = pd.read_csv(
        "test_data.csv"
    )
    
    return df

test_data = load_test_data()

# ============================================================
# Unicode Confusable Characters
# ============================================================
CONFUSABLE_MAP = str.maketrans({
    # Greek
    "ρ": "p", "Ρ": "P",
    "υ": "u", "Υ": "U",
    "ο": "o", "Ο": "O",
    "α": "a", "Α": "A",
    "ε": "e", "Ε": "E",

    # Cyrillic
    "а": "a", "А": "A",
    "е": "e", "Е": "E",
    "о": "o", "О": "O",
    "р": "p", "Р": "P",
    "с": "c", "С": "C",
    "х": "x", "Х": "X",
    "у": "y", "У": "Y",
    "і": "i", "І": "I",
    "ј": "j", "Ј": "J",
    "ѕ": "s",
    "ԁ": "d",
    "ԍ": "g",
    "ԛ": "q",

    # Letterlike Symbols
    "ℓ": "l",
    "ℒ": "L",
    "℮": "e",
    "ℯ": "e",
    "ℊ": "g",
    "ℴ": "o",

    # Squared Letters
    "🅰": "A",
    "🅱": "B",
    "🅲": "C",
    "🅳": "D",
    "🅴": "E",
    "🅵": "F",
    "🅶": "G",
    "🅷": "H",
    "🅸": "I",
    "🅹": "J",
    "🅺": "K",
    "🅻": "L",
    "🅼": "M",
    "🅽": "N",
    "🅾": "O",
    "🅿": "P",
    "🆀": "Q",
    "🆁": "R",
    "🆂": "S",
    "🆃": "T",
    "🆄": "U",
    "🆅": "V",
    "🆆": "W",
    "🆇": "X",
    "🆈": "Y",
    "🆉": "Z",

    # Misc
    "ı": "i",
    "ſ": "s",
})

# ============================================================
# Merge Enclosed Characters
# ============================================================
def merge_enclosed_chars(text):
    pattern = r'(?:【[^】]】){2,}'

    def repl(match):

        chars = re.findall(
            r'【([^】])】',
            match.group()
        )

        return ''.join(chars)

    return re.sub(
        pattern,
        repl,
        text
    )

# ============================================================
# Text Cleaning
# ============================================================
def clean_text(text):
    if pd.isna(text):
        return ""

    # --------------------------------------------------------
    # Unicode normalization
    # --------------------------------------------------------
    text = unicodedata.normalize(
        "NFKC",
        text
    )

    # --------------------------------------------------------
    # Variation Selector
    # --------------------------------------------------------
    text = text.replace(
        "\ufe0f",
        ""
    )

    # --------------------------------------------------------
    # Zero Width Character
    # --------------------------------------------------------
    text = re.sub(
        r'[\u200B-\u200D\uFEFF]',
        '',
        text
    )

    # --------------------------------------------------------
    # Homoglyph
    # --------------------------------------------------------
    text = text.translate(
        CONFUSABLE_MAP
    )

    # --------------------------------------------------------
    # Gabungkan karakter dekoratif
    # --------------------------------------------------------
    text = merge_enclosed_chars(
        text
    )

    # --------------------------------------------------------
    # Unicode -> ASCII
    # --------------------------------------------------------
    text = unidecode(
        text
    )

    # --------------------------------------------------------
    # Lowercase
    # --------------------------------------------------------
    text = text.lower()

    # --------------------------------------------------------
    # Hapus timestamp
    # --------------------------------------------------------
    text = re.sub(
        r'\b\d{1,2}[:.]\d{2}(?:[:.]\d{2})?\s*(?:AM|PM|WIB|WITA|WIT)?\b',
        ' ',
        text,
        flags=re.IGNORECASE
    )

    # --------------------------------------------------------
    # Hapus tanggal numerik
    # --------------------------------------------------------
    text = re.sub(
        r'\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b',
        ' ',
        text
    )

    # --------------------------------------------------------
    # Hapus tanggal dengan nama bulan
    # --------------------------------------------------------
    bulan = (
        r'januari|februari|maret|april|mei|juni|juli|agustus|'
        r'september|oktober|november|desember|'
        r'january|february|march|april|may|june|july|august|'
        r'september|october|november|december'
    )

    text = re.sub(
        rf'\b\d{{1,2}}\s+(?:{bulan})\s+\d{{4}}\b',
        ' ',
        text,
        flags=re.IGNORECASE
    )

    # --------------------------------------------------------
    # Hapus tahun
    # --------------------------------------------------------
    text = re.sub(
        r'\b(?:19|20)\d{2}\b',
        ' ',
        text
    )

    # --------------------------------------------------------
    # URL
    # --------------------------------------------------------
    text = re.sub(
        r'https?://\S+|www\.\S+',
        ' ',
        text
    )

    # --------------------------------------------------------
    # Mention
    # --------------------------------------------------------
    text = re.sub(
        r'@\w+',
        ' ',
        text
    )

    # --------------------------------------------------------
    # Hashtag
    # --------------------------------------------------------
    text = re.sub(
        r'#',
        '',
        text
    )

    # --------------------------------------------------------
    # Emoji
    # --------------------------------------------------------
    text = re.sub(
        r'['
        r'\U0001F600-\U0001F64F'
        r'\U0001F300-\U0001F5FF'
        r'\U0001F680-\U0001F6FF'
        r'\U0001F1E0-\U0001F1FF'
        r'\U00002700-\U000027BF'
        r'\U000024C2-\U0001F251'
        r']+',
        ' ',
        text
    )

    # --------------------------------------------------------
    # Sisakan huruf, angka, dan spasi
    # --------------------------------------------------------
    text = re.sub(
        r'[^A-Za-z0-9\s]',
        ' ',
        text
    )

    # --------------------------------------------------------
    # Rapikan spasi
    # --------------------------------------------------------
    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text

# ============================================================
# Tokenizing dan Finalization
# ============================================================
def preprocess_text(text):
    cleaned_text = clean_text(
        text
    )
    tokens = word_tokenize(
        cleaned_text
    )
    final_text = " ".join(
        tokens
    )

    return final_text

# ============================================================
# Get Samples From Test Data
# ============================================================
gambling_samples = (
    test_data[
        test_data["label"] == "Gambling"
    ]["final_text"]
    .dropna()
    .drop_duplicates()
    .sample(
        n=min(
            2,
            test_data[
                test_data["label"] == "Gambling"
            ]["final_text"]
            .dropna()
            .drop_duplicates()
            .shape[0]
        ),
        random_state=42
    )
    .tolist()
)

non_gambling_samples = (
    test_data[
        test_data["label"] == "Non_Gambling"
    ]["final_text"]
    .dropna()
    .drop_duplicates()
    .sample(
        n=min(
            2,
            test_data[
                test_data["label"] == "Non_Gambling"
            ]["final_text"]
            .dropna()
            .drop_duplicates()
            .shape[0]
        ),
        random_state=42
    )
    .tolist()
)

# ============================================================
# Set Sample Function
# ============================================================
def set_sample(text):
    st.session_state.input_text = text

# ============================================================
# Initialize Session State
# ============================================================
if "input_text" not in st.session_state:

    st.session_state.input_text = ""

# ============================================================
# Streamlit Interface
# ============================================================
st.title(
    "🔍 Klasifikasi Komentar Judi Online"
)

st.write(
    "Masukkan komentar untuk melakukan klasifikasi "
    "menggunakan model SVM."
)

# ============================================================
# Sample Comments
# ============================================================
st.subheader(
    "Contoh Komentar"
)

st.caption(
    "Klik salah satu contoh untuk mengisikannya "
    "ke dalam kolom input."
)

col1, col2 = st.columns(2)

# ============================================================
# Gambling Samples
# ============================================================
with col1:
    st.markdown(
        "**🎰 Gambling**"
    )
    for i, sample in enumerate(
        gambling_samples
    ):
        st.button(
            sample,
            key=f"gambling_{i}",
            use_container_width=True,
            on_click=set_sample,
            args=(sample,)
        )

# ============================================================
# Non-Gambling Samples
# ============================================================
with col2:
    st.markdown(
        "**💬 Non-Gambling**"
    )
    for i, sample in enumerate(
        non_gambling_samples
    ):
        st.button(
            sample,
            key=f"non_gambling_{i}",
            use_container_width=True,
            on_click=set_sample,
            args=(sample,)
        )

# ============================================================
# Input Text
# ============================================================
input_text = st.text_area(
    "Masukkan komentar:",
    value=st.session_state.input_text,
    placeholder=(
        "Ketik komentar sendiri atau "
        "pilih contoh di atas..."
    ),
    height=150
)

st.session_state.input_text = input_text

# ============================================================
# Prediction
# ============================================================
if st.button(
    "Prediksi",
    use_container_width=True
):
    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------
    if input_text.strip() == "":
        st.warning(
            "Silakan masukkan komentar terlebih dahulu."
        )
    else:
        # ----------------------------------------------------
        # Preprocessing
        # ----------------------------------------------------
        final_text = preprocess_text(
            input_text
        )

        # ----------------------------------------------------
        # TF-IDF
        # ----------------------------------------------------
        text_vector = tfidf.transform(
            [final_text]
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------
        prediction = model.predict(
            text_vector
        )
        predicted_label = label_encoder.inverse_transform(
            prediction
        )[0]

        # ----------------------------------------------------
        # Result
        # ----------------------------------------------------
        st.subheader(
            "Hasil Klasifikasi"
        )

        if predicted_label == "Gambling":
            st.error(
                "Prediksi: Gambling"
            )
        else:
            st.success(
                "Prediksi: Non_Gambling"
            )
