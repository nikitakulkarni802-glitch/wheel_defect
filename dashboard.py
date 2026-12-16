import io
import os
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Railway Defect Control Dashboard",
    page_icon="🚆",
    layout="wide",
)


def get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, os.getenv(key, default)))
    except Exception:
        return os.getenv(key, default)


GITHUB_REPO = get_secret("GITHUB_REPO", "").strip()
GITHUB_BRANCH = get_secret("GITHUB_BRANCH", "main").strip()
GITHUB_TOKEN = get_secret("GITHUB_TOKEN", "").strip()

OUTPUT_DIR = "screen_inspector_output"
ALERTS_DIR = os.path.join(OUTPUT_DIR, "alerts")
CSV_PATH = os.path.join(OUTPUT_DIR, "inspection_log.csv")
CONSOLE_PATH = os.path.join(OUTPUT_DIR, "console.log")

CSV_COLUMNS = [
    "Timestamp", "Source", "Category", "Severity", "Wagon_ID", "Details", "Snapshot_File", "Email_Status"
]


def _api_headers():
    headers = {"Accept": "application/vnd.github.raw+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def fetch_remote_bytes(repo_rel_path: str) -> bytes | None:
    if not GITHUB_REPO:
        return None
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{repo_rel_path}?ref={GITHUB_BRANCH}"
    try:
        r = requests.get(url, headers=_api_headers(), timeout=8)
        if r.status_code == 200:
            return r.content
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600)
def fetch_cached_snapshot_bytes(snap_filename: str) -> bytes | None:
    return fetch_remote_bytes(f"{OUTPUT_DIR}/alerts/{snap_filename}")


def load_csv() -> pd.DataFrame:
    raw_bytes = fetch_remote_bytes(f"{OUTPUT_DIR}/inspection_log.csv")
    if raw_bytes:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    elif os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
    else:
        return pd.DataFrame(columns=CSV_COLUMNS)

    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = "Logged" if col == "Email_Status" else ""
    return df[CSV_COLUMNS]


def load_console() -> str:
    raw_bytes = fetch_remote_bytes(f"{OUTPUT_DIR}/console.log")
    if raw_bytes:
        return raw_bytes.decode("utf-8", errors="ignore")
    if os.path.exists(CONSOLE_PATH):
        with open(CONSOLE_PATH, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return "Waiting for PyCharm console output..."


def get_image_data(snap_filename: str):
    local_file = os.path.join(ALERTS_DIR, snap_filename)
    if os.path.exists(local_file):
        return local_file
    if GITHUB_REPO and snap_filename:
        return fetch_cached_snapshot_bytes(snap_filename)
    return None


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Defects")
        ws = writer.sheets["Defects"]
        ws.freeze_panes = "A2"
        for idx, col in enumerate(df.columns, start=1):
            width = max(df[col].astype(str).map(len).max() if not df.empty else 12, len(col)) + 4
            ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = min(width, 55)
    return buf.getvalue()


# =========================================================
# DASHBOARD UI
# =========================================================
if "ack_snaps" not in st.session_state:
    st.session_state["ack_snaps"] = set()

st.title("🚆 Railway Defect Control Room — Live Dashboard")
st.caption("Real-Time Feed from PyCharm `main.py` • Defect Snapshots, Excel Export, Email Alerts & Live Console")

if not GITHUB_REPO:
    st.warning("⚠️ `GITHUB_REPO` is not configured in Streamlit Secrets yet. Add `GITHUB_REPO` and `GITHUB_TOKEN` in App Settings → Secrets.")

with st.sidebar:
    st.header("🎛️ Live Stream Controls")
    live_mode = st.toggle("Live Stream (2s Refresh)", value=True)
    if st.button("🔄 Refresh Now", use_container_width=True):
        st.rerun()

    st.divider()
    sev_filter = st.multiselect(
        "Filter Severity",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
    )
    search_text = st.text_input("Search Wagon ID / Defect", placeholder="e.g. pipe, door, BOXN...")


@st.fragment(run_every=2 if live_mode else None)
def live_board():
    df = load_csv()
    console_out = load_console()

    # 1. Immediate Action Banner for Latest Unacknowledged CRITICAL / HIGH Defect
    if not df.empty:
        urgent = df[
            (df["Severity"].isin(["CRITICAL", "HIGH"]))
            & (~df["Snapshot_File"].isin(st.session_state["ack_snaps"]))
        ]
        if not urgent.empty:
            top = urgent.iloc[-1]
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.error(
                        f"🚨 **IMMEDIATE ACTION REQUIRED — [{top['Severity']}] {top['Category']}**\n\n"
                        f"**Wagon / Location:** `{top['Wagon_ID']}` • **Time:** `{top['Timestamp']}`\n\n"
                        f"**Details:** {top['Details']}\n\n"
                        f"**Email Alert:** `{top['Email_Status']}`"
                    )
                with c2:
                    img = get_image_data(str(top["Snapshot_File"]))
                    if img:
                        st.image(img, use_container_width=True)
                    if st.button("✅ Acknowledge Action", key=f"ack_{top['Snapshot_File']}", use_container_width=True):
                        st.session_state["ack_snaps"].add(top["Snapshot_File"])
                        st.rerun()

    # 2. KPIs
    total = len(df)
    crit = int((df["Severity"] == "CRITICAL").sum()) if not df.empty else 0
    high = int((df["Severity"] == "HIGH").sum()) if not df.empty else 0
    emailed = int(df["Email_Status"].astype(str).str.contains("Sent", case=False).sum()) if not df.empty else 0
    last_log = console_out.strip().splitlines()[-1] if console_out.strip() else "Idle"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Defects", total)
    k2.metric("CRITICAL", crit)
    k3.metric("HIGH", high)
    k4.metric("Emails Sent", emailed)
    k5.metric("Latest Console Log", last_log[:28] + ("..." if len(last_log) > 28 else ""))

    view_df = df.copy()
    if not view_df.empty:
        if sev_filter:
            view_df = view_df[view_df["Severity"].isin(sev_filter)]
        if search_text:
            m = (
                view_df["Wagon_ID"].astype(str).str.contains(search_text, case=False, na=False)
                | view_df["Category"].astype(str).str.contains(search_text, case=False, na=False)
                | view_df["Details"].astype(str).str.contains(search_text, case=False, na=False)
            )
            view_df = view_df[m]
        view_df = view_df.iloc[::-1]

    # 3. Four Core Views
    t_snaps, t_excel, t_email, t_console = st.tabs([
        "📸 Defect Snapshots (alerts/)",
        "📊 CSV & Excel Report",
        "📧 Email Dispatch Status",
        "🖥️ Live PyCharm Console",
    ])

    with t_snaps:
        if view_df.empty:
            st.info("No defects captured yet. Start `main.py` in PyCharm.")
        else:
            cols = st.columns(3)
            for i, (_, row) in enumerate(view_df.iterrows()):
                with cols[i % 3]:
                    with st.container(border=True):
                        sev = str(row["Severity"])
                        icon = "🔴" if sev == "CRITICAL" else ("🟠" if sev == "HIGH" else "🟡")
                        st.markdown(f"**{icon} [{sev}] {row['Category']}**")
                        st.caption(f"🕒 {row['Timestamp']} • 🚃 `{row['Wagon_ID']}`")
                        img = get_image_data(str(row["Snapshot_File"]))
                        if img:
                            st.image(img, use_container_width=True)
                        else:
                            st.warning("Loading snapshot...")
                        st.write(row["Details"])
                        st.caption(f"📧 `{row['Email_Status']}` | 🤖 `{row['Source']}`")

    with t_excel:
        h1, h2 = st.columns([3, 1])
        with h1:
            st.subheader("Inspection Log (`inspection_log.csv`)")
        with h2:
            st.download_button(
                "📥 Download Excel (.xlsx)",
                data=to_excel_bytes(view_df if not view_df.empty else df),
                file_name=f"railway_defects_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        st.dataframe(view_df, use_container_width=True, hide_index=True)

    with t_email:
        st.subheader("Automated Email Alerts")
        if df.empty:
            st.info("No email alerts triggered yet.")
        else:
            st.dataframe(
                view_df[["Timestamp", "Severity", "Category", "Wagon_ID", "Email_Status", "Snapshot_File"]],
                use_container_width=True,
                hide_index=True,
            )

    with t_console:
        st.subheader("Live PyCharm Terminal Output (`console.log`)")
        st.code(console_out, language="log")


live_board()