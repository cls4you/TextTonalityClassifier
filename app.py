from typing import Tuple, Dict, List
import streamlit as st
from transformers import pipeline
import joblib
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import io
import base64
from collections import Counter

from youtube_parser import (
    is_youtube_link, clean_text, has_latin_letters, get_comments
)


# Глобальное кэширование модели
@st.cache_resource
def _load_model_and_labels() -> Tuple[pipeline, List[str]]:
    """Глобальная загрузка модели и списка эмоций."""
    pipe = pipeline(
        "text-classification",
        model="my_bert_tiny_emotions",
        tokenizer="my_bert_tiny_emotions",
        device=-1,
        top_k=None,
        function_to_apply="softmax"
    )
    le = joblib.load("label_encoder_bert_tiny.pkl")
    return pipe, list(le.classes_)


# Загружаем один раз при старте
PIPE, EMOTIONS = _load_model_and_labels()


class EmotionAnalyzerApp:
    """Главное приложение для анализа эмоций."""

    # Цветовая палитра
    COLORS = [
        "#E74C3C", "#F1C40F", "#F39C12", "#FF6B35",
        "#27AE60", "#2ECC71", "#EC407A", "#2980B9",
        "#9B59B6", "#8E44AD", "#3498DB", "#E91E63", "#795548"
    ]

    def __init__(self) -> None:
        st.set_page_config(page_title="Детектор эмоций", layout="centered")
        self.pipe = PIPE
        self.emotions = EMOTIONS
        self.emotion_to_color = {
            emo.lower(): self.COLORS[i % len(self.COLORS)]
            for i, emo in enumerate(self.emotions)
        }
        self._load_styles()
        self._init_session_state()

    def _load_styles(self) -> None:
        """Загрузка CSS."""
        try:
            with open("styles.css", encoding="utf-8") as f:
                st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
        except FileNotFoundError:
            st.error("Файл styles.css не найден в папке проекта!")

        st.markdown("<h1>Распознавание эмоций в тексте</h1>", unsafe_allow_html=True)

    def _init_session_state(self) -> None:
        if "messages" not in st.session_state:
            st.session_state.messages = []

    def predict_emotion(self, text: str) -> Tuple[str, float]:
        if not text.strip():
            return "neutral", 1.0
        results = self.pipe(text)[0]
        best = max(results, key=lambda x: x["score"])
        label, score = best["label"], best["score"]
        if label.startswith("LABEL_"):
            idx = int(label.replace("LABEL_", ""))
            return self.emotions[idx], score
        return label.lower(), score

    def get_pie_chart(self, count: Counter[str], total: int) -> str:
        if total == 0:
            return ""

        sorted_items = sorted(count.items(), key=lambda x: x[1], reverse=True)
        labels = [emo.capitalize() for emo, _ in sorted_items]
        sizes = [cnt / total * 100 for _, cnt in sorted_items]
        counts = [cnt for _, cnt in sorted_items]
        colors = [self.emotion_to_color.get(emo.lower(), "#999999") for emo, _ in sorted_items]

        fig, ax = plt.subplots(figsize=(10, 7))
        wedges, _ = ax.pie(sizes, colors=colors, startangle=90, counterclock=False)

        for i, wedge in enumerate(wedges[:5]):
            ang = (wedge.theta2 - wedge.theta1) / 2.0 + wedge.theta1
            x = 0.6 * np.cos(ang * np.pi / 180)
            y = 0.6 * np.sin(ang * np.pi / 180)
            ax.text(x, y, str(i + 1), ha="center", va="center",
                    fontsize=18, fontweight="bold", color="white")

        legend_labels = [
            f"{i+1}. {lab} ({sz:.1f}% — {cnt})"
            for i, (lab, sz, cnt) in enumerate(zip(labels, sizes, counts))
        ]
        ax.legend(
            wedges, legend_labels,
            title="Эмоции",
            loc="center left",
            bbox_to_anchor=(1, 0, 0.5, 1),
            fontsize=17,
            title_fontsize=17
        )

        ax.set_title("Распределение эмоций в комментариях", fontsize=24, pad=30)
        ax.axis("equal")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def render_messages(self) -> None:
        st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
        for msg in st.session_state.messages:
            t = msg["time"].strftime("%H:%M")
            if msg["role"] == "user":
                st.markdown(
                    f"<div class='user-msg'><div class='label-you'>Вы</div>{msg['content']}<div class='time-stamp'>{t}</div></div>",
                    unsafe_allow_html=True,
                )
            else:
                if "content" in msg:
                    st.markdown(
                        f"<div class='bot-msg'><div class='label-bot'>ИИ</div>{msg['content']}<div class='time-stamp'>{t}</div></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    e, c = msg["emotion"].capitalize(), msg["confidence"]
                    st.markdown(
                        f"<div class='bot-msg'><div class='label-bot'>ИИ</div>"
                        f"Эмоция: <b style='font-size:1.4rem;'>{e}</b> (уверенность {c:.1%})"
                        f"<div class='time-stamp'>{t}</div></div>",
                        unsafe_allow_html=True,
                    )
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<script>parent.document.querySelector('.chat-container')?.scrollTo(0,999999)</script>", unsafe_allow_html=True)

    def handle_input(self) -> None:
        processing = any(m.get("is_processing") for m in st.session_state.messages)

        if not processing and st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            st.session_state.messages.append({
                "role": "assistant",
                "content": "Обрабатываю Ваш запрос…",
                "time": datetime.now(),
                "is_processing": True
            })
            st.rerun()

        if processing:
            st.session_state.messages = [m for m in st.session_state.messages if not m.get("is_processing")]
            prompt = st.session_state.messages[-1]["content"]

            if is_youtube_link(prompt):
                self._process_youtube(prompt)
            else:
                self._process_text(prompt)

            st.rerun()

    def _process_youtube(self, url: str) -> None:
        try:
            comments = get_comments(url)
            found_text = f"Найдено {len(comments)} комментария под видео."

            if not comments:
                content = f"{found_text}<br>Комментарии отключены или недоступны."
            else:
                cleaned = [clean_text(c) for c in comments if clean_text(c)]
                if not cleaned:
                    content = f"{found_text}<br>Нет комментариев на английском языке."
                else:
                    emo_list = [self.predict_emotion(c)[0] for c in cleaned]
                    count = Counter(emo_list)
                    img = self.get_pie_chart(count, len(cleaned))
                    content = (
                        f"{found_text}<br>"
                        f"<img src='data:image/png;base64,{img}' "
                        f"style='width:100%; max-width:700px; border-radius:16px; "
                        f"box-shadow: 0 4px 16px rgba(0,0,0,0.2);'>"
                    )
        except Exception as e:
            content = f"Ошибка: {str(e)}"

        st.session_state.messages.append({"role": "assistant", "content": content, "time": datetime.now()})

    def _process_text(self, text: str) -> None:
        if not has_latin_letters(text):
            content = "Я обучен корректно классифицировать только предложения на английском языке."
            st.session_state.messages.append({"role": "assistant", "content": content, "time": datetime.now()})
        else:
            emotion, confidence = self.predict_emotion(text)
            st.session_state.messages.append({
                "role": "assistant",
                "emotion": emotion,
                "confidence": confidence,
                "time": datetime.now()
            })

    def run(self) -> None:
        self.render_messages()
        self.handle_input()

        if prompt := st.chat_input("Введите текст на английском или ссылку на YouTube..."):
            if prompt.strip():
                st.session_state.messages.append({
                    "role": "user",
                    "content": prompt,
                    "time": datetime.now()
                })
                st.rerun()


if __name__ == "__main__":
    app = EmotionAnalyzerApp()
    app.run()