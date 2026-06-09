import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns
st.set_page_config(
    page_title="Анализ тональности отзывов",
    layout="wide"
)

st.title("ИИС: Анализ тональности отзывов")

@st.cache_resource
def load_stopwords():
    nltk.download('stopwords')
    return set(stopwords.words('russian'))

stop_words = load_stopwords()

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(r'[^а-яёa-z\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    tokens = text.split()

    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    return ' '.join(tokens)
st.sidebar.header("Настройки системы")

uploaded_file = st.sidebar.file_uploader(
    "Загрузите CSV файл",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine='python',
            on_bad_lines='skip'
        )

        st.write("### Предпросмотр данных")
        st.dataframe(df.head())

    except Exception as e:
        st.error(f"Ошибка загрузки файла: {e}")
        st.stop()

    text_col = st.sidebar.selectbox(
        "Выберите колонку с текстом",
        df.columns
    )

    target_col = st.sidebar.selectbox(
        "Выберите колонку с тональностью",
        df.columns
    )

    model_choice = st.sidebar.selectbox(
        "Выберите модель",
        [
            "Логистическая регрессия",
            "Случайный лес",
            "Наивный Байес"
        ]
    )

    use_smote = st.sidebar.checkbox(
        "Использовать SMOTE"
    )

    if st.sidebar.button("Начать обучение"):

        df = df.dropna(subset=[text_col, target_col])

        df[text_col] = df[text_col].astype(str)

        with st.spinner("Очистка текста..."):

            df['cleaned_text'] = df[text_col].apply(preprocess_text)

            df['cleaned_text'] = (
                df['cleaned_text']
                .fillna('')
                .astype(str)
            )

            df = df[
                df['cleaned_text'].str.strip() != ''
            ]

        st.write("### Тексты после очистки")
        st.dataframe(df[['cleaned_text']].head())

        st.write(f"Количество текстов: {len(df)}")

        if len(df) == 0:
            st.error(
                "После очистки не осталось текстов.\n"
                "Проверьте датасет."
            )
            st.stop()

        with st.spinner("Векторизация текста..."):

            try:

                vectorizer = TfidfVectorizer(
                    max_features=5000
                )

                X = vectorizer.fit_transform(
                    df['cleaned_text']
                )

                y = df[target_col]

            except Exception as e:
                st.error(f"Ошибка векторизации: {e}")
                st.stop()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        if use_smote:

            with st.spinner("Балансировка классов..."):

                try:
                    smote = SMOTE(random_state=42)

                    X_train, y_train = smote.fit_resample(
                        X_train,
                        y_train
                    )

                except Exception as e:
                    st.warning(
                        f"SMOTE не применён: {e}"
                    )


        if model_choice == "Логистическая регрессия":

            model = LogisticRegression(
                max_iter=1000,
                class_weight='balanced'
            )

        elif model_choice == "Случайный лес":

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

        else:

            model = MultinomialNB()


        with st.spinner(f"Обучение модели: {model_choice}"):

            try:

                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)

            except Exception as e:
                st.error(f"Ошибка обучения: {e}")
                st.stop()

        st.success("Обучение завершено!")


        st.write("## Оценка качества")

        acc = accuracy_score(y_test, y_pred)

        st.write(f"### Accuracy: {acc:.4f}")

        st.write("### Отчёт классификации")

        st.code(
            classification_report(y_test, y_pred),
            language='text'
        )


        st.write("### Матрица ошибок")

        fig, ax = plt.subplots(figsize=(5, 3))

        sns.heatmap(
            confusion_matrix(y_test, y_pred),
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=ax
        )

        plt.xlabel("Предсказанные")
        plt.ylabel("Истинные")

        st.pyplot(fig, use_container_width=False)


        st.session_state['model'] = model
        st.session_state['vectorizer'] = vectorizer


if 'model' in st.session_state:

    st.write("## Проверка нового отзыва")

    user_input = st.text_area(
        "Введите текст отзыва"
    )

    if st.button("Анализировать"):

        if user_input.strip() == '':

            st.warning("Введите текст!")

        else:

            model = st.session_state['model']
            vectorizer = st.session_state['vectorizer']

            cleaned = preprocess_text(user_input)

            if cleaned.strip() == '':
                st.warning(
                    "После очистки текст пустой."
                )
                st.stop()

            vec = vectorizer.transform([cleaned])

            pred = model.predict(vec)

            st.success(
                f"Результат предсказания: {pred[0]}"
            )

else:

    st.info(
        "Загрузите датасет и обучите модель."
    )
