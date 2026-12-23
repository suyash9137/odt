"""Sightline AI Vision Intelligence Platform — Main Entrypoint."""
from __future__ import annotations

import atexit

import streamlit as st

from engine import MODEL_MANAGER
from ui.components import init_state, sidebar_controls
from ui.screens import (
    screen_analytics,
    screen_command_center,
    screen_history,
    screen_live_vision,
    screen_model_lab,
    screen_video_intelligence,
)
from ui.theme import inject_theme


def _shutdown() -> None:
    try:
        MODEL_MANAGER.clear()
    except Exception:
        pass


atexit.register(_shutdown)

st.set_page_config(page_title="Sightline | AI Vision Intelligence", page_icon="◎", layout="wide")
inject_theme()
init_state()
screen = sidebar_controls()

ROUTES = {
    "Command Center": screen_command_center,
    "Live Vision": screen_live_vision,
    "Video Intelligence": screen_video_intelligence,
    "Analytics": screen_analytics,
    "Model Lab": screen_model_lab,
    "History": screen_history,
}
ROUTES[screen]()
