"""Custom dark AI surveillance & computer-vision workspace theme."""
from __future__ import annotations

import html
import streamlit as st

CUSTOM_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-root: #0a0f14;
  --bg-panel: #111821;
  --bg-elevated: #17212c;
  --border-subtle: #243242;
  --accent-amber: #ffc23d;
  --accent-cyan: #38bdf8;
  --accent-green: #34d399;
  --accent-red: #f87171;
  --text-main: #e6edf3;
  --text-muted: #8b9bb0;
}

.stApp {
  background: radial-gradient(circle at 15% 0%, #131e2b 0%, var(--bg-root) 55%);
  color: var(--text-main);
  font-family: 'Archivo', sans-serif;
}

[data-testid="stSidebar"] {
  background: #0e141c;
  border-right: 1px solid var(--border-subtle);
}

[data-testid="stHeader"] {
  background: transparent;
}

h1, h2, h3, h4 {
  font-family: 'Archivo', sans-serif !important;
  letter-spacing: -0.02em;
  color: #f3f7fa;
}

.block-container {
  max-width: 1440px;
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}

.stButton button, .stDownloadButton button {
  border-radius: 6px;
  border: 1px solid #2e4053;
  background: var(--bg-elevated);
  color: var(--text-main);
  font-weight: 500;
  transition: all 0.15s ease;
}

.stButton button:hover, .stDownloadButton button:hover {
  border-color: var(--accent-cyan);
  background: #1d2a38;
}

.stButton button[kind="primary"] {
  background: var(--accent-amber);
  border-color: var(--accent-amber);
  color: #0b1014;
  font-weight: 700;
}

.stButton button[kind="primary"]:hover {
  background: #ffd166;
  border-color: #ffd166;
}

[data-testid="stImage"] img, video {
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}

.vision-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.9rem 1.2rem;
  background: linear-gradient(90deg, #121b26 0%, #0f1620 100%);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--accent-amber);
  border-radius: 8px;
  margin-bottom: 1.1rem;
}

.vision-header h1 {
  margin: 0;
  font-size: 1.45rem;
  font-weight: 700;
}

.vision-header p {
  margin: 0.15rem 0 0;
  color: var(--text-muted);
  font-size: 0.88rem;
}

.hud-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 8px;
  margin: 0.65rem 0 1.1rem;
}

.hud-card {
  background: var(--bg-panel);
  border: 1px solid var(--border-subtle);
  border-top: 2px solid var(--accent-amber);
  border-radius: 6px;
  padding: 0.75rem 0.9rem;
}

.hud-card.cyan { border-top-color: var(--accent-cyan); }
.hud-card.green { border-top-color: var(--accent-green); }
.hud-card.red { border-top-color: var(--accent-red); }

.hud-card b {
  display: block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.45rem;
  font-weight: 600;
  color: #f8fafc;
}

.hud-card span {
  display: block;
  color: var(--text-muted);
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-top: 0.15rem;
}

.pill {
  display: inline-block;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  font-weight: 600;
  border: 1px solid var(--border-subtle);
  background: var(--bg-elevated);
  color: var(--text-main);
}
.pill.ok { border-color: #1f6f54; background: #0f2c23; color: var(--accent-green); }
.pill.warn { border-color: #7c5c16; background: #2c210b; color: var(--accent-amber); }
.pill.crit { border-color: #7f2929; background: #2f1212; color: var(--accent-red); }
.pill.info { border-color: #1f5573; background: #0e2533; color: var(--accent-cyan); }

.event-row {
  padding: 0.5rem 0.75rem;
  background: var(--bg-panel);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  margin-bottom: 0.4rem;
  font-size: 0.85rem;
}

.event-row code {
  font-family: 'JetBrains Mono', monospace;
  color: var(--accent-cyan);
  background: transparent;
}
</style>"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def page_banner(title: str, subtitle: str, badge: str = "LOCAL VISION ENGINE", tone: str = "info") -> None:
    st.markdown(
        f"""<div class="vision-header">
            <div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>
            <span class="pill {tone}">{html.escape(badge)}</span>
        </div>""",
        unsafe_allow_html=True,
    )


def render_hud(items: list[tuple[str, str | int | float, str]]) -> None:
    """Render telemetry cards. items: list of (label, value, tone_class)."""
    cards = []
    for label, val, tone in items:
        cls = f"hud-card {tone}".strip()
        cards.append(f'<div class="{cls}"><b>{html.escape(str(val))}</b><span>{html.escape(label)}</span></div>')
    st.markdown(f'<div class="hud-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_event_list(events: list[dict], limit: int = 25) -> None:
    if not events:
        st.caption("No events recorded yet.")
        return
    for ev in reversed(events[-limit:]):
        sev = ev.get("severity", "info")
        tone = "crit" if sev == "critical" else ("warn" if sev == "warning" else "info")
        ts = ev.get("timestamp_sec", 0.0)
        fidx = ev.get("frame_idx", 0)
        etype = ev.get("event_type", "event")
        msg = ev.get("message", "")
        st.markdown(
            f'<div class="event-row"><span class="pill {tone}">{html.escape(sev.upper())}</span> '
            f'<code>[{ts:.2f}s | F{fidx}]</code> <b>{html.escape(str(etype))}</b> — {html.escape(str(msg))}</div>',
            unsafe_allow_html=True,
        )
