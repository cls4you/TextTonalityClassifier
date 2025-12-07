from typing import List, Optional
from youtube_comment_downloader import YoutubeCommentDownloader
import re


def is_youtube_link(url: str) -> bool:
    """Проверка, является ли строка ссылкой на YouTube."""
    return url.startswith(("https://www.youtube.com/", "https://youtu.be/"))


def clean_text(text: str) -> str:
    """
    Очистка текста комментария: оставляем только латиницу, цифры и базовую пунктуацию.
    """
    return re.sub(r"[^a-zA-Z0-9\s.,!?;:\-\"']", "", text).strip()


def has_latin_letters(text: str) -> bool:
    """Проверка наличия хотя бы одной латинской буквы в тексте."""
    return bool(re.search(r"[a-zA-Z]", text))


def get_comments(video_url: str) -> List[str]:
    """
    Загрузка комментариев с YouTube видео.

    Args:
        video_url (str): Ссылка на YouTube видео.

    Returns:
        List[str]: Список сырых текстов комментариев.
    """
    downloader = YoutubeCommentDownloader()
    comments = []
    try:
        for comment in downloader.get_comments_from_url(video_url, sort_by=1):
            comments.append(comment["text"])
    except Exception:
        pass
    return comments