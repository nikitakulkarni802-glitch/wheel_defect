import base64
import csv
import io
import os
import queue
import re
import smtplib
import tempfile
import threading
import time
from datetime import datetime
from email.message import EmailMessage
from typing import List, Literal, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

st.set_page_config(
    page_title="Indian Railways Live Defect Monitor",
    page_icon="🚆",
    layout="wide",
)


# =========================================================
# 1. CONFIGURATION (READS FROM STREAMLIT SECRETS)
# =========================================================
def get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, os.getenv(key, default)))
    except Exception:
        return os.getenv(key, default)


GEMINI_API_KEY = get_secret("GEMINI_API_KEY", "")
GROQ_API_KEY   = get_secret("GROQ_API_KEY", "")
ZAI_API_KEY    = get_secret("ZAI_API_KEY", "")

ENABLE_OLLAMA_FALLBACK = False
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL    = "gemma4:e4b"

USE_COLLAGE_MODE = True

# --- EMAIL ALERT SETTINGS (GMAIL SMTP) ---
EMAIL_ENABLED = str(get_secret("EMAIL_ENABLED", "true")).lower() == "true"
SENDER_EMAIL = get_secret("SENDER_EMAIL", "srdso.solapur@gmail.com")
SENDER_APP_PASSWORD = get_secret("SENDER_APP_PASSWORD", "")
RECIPIENT_EMAIL = get_secret("RECIPIENT_EMAIL", "kulkarnisupriyaniku874@gmail.com")

EMAIL_TRIGGER_CATEGORIES = {
    "Derailment / Off-Track Wheel",
    "Train Parting / Uncoupling",
    "Track / Rail Abnormality",
    "OHE / Electrical Abnormality",
    "Fire / Smoke / Sparks",
    "Wheel / Bogie / Suspension Defect",
    "Open Door",
    "Partially Open Door",
    "Hanging Part (Underframe/Bogie)",
    "Hanging Part (Handbrake Wheel)",
    "Wagon Body Bulge / Structural Damage",
    "Tank Wagon Open Dome / Leakage",
    "Spilling / Shifted / Protruding Load",
    "Coupling / CBC / Buffer / Hose Defect",
    "Missing Tail Lamp / LV Board",
    #"Passenger Safety / Trespassing Hazard",
    "Other Safety Defect",
}
EMAIL_COOLDOWN_SEC = 15

# --- AI & CAPTURE SETTINGS (TUNED FOR 45-DEGREE MINOR HANGING PARTS) ---
MODEL_FALLBACK_LIST = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL    = "qwen/qwen3.8-27b"

ZAI_BASE_URL  = "https://api.z.ai/api/paas/v4/"
ZAI_MODEL     = "glm-4.6v-flash"

# Underframe / Wheel Zoom & Shadow Enhancement (Crucial for 45° angle hanging pipes)
ENABLE_UNDERFRAME_ZOOM = True
UNDERFRAME_Y_START     = 0.35   # Top of wheel/underframe band (35% down from top; covers diagonal 45° tracks)
UNDERFRAME_Y_END       = 1.00   # Bottom of frame (100%)
UNDERFRAME_GAMMA       = 1.45   # Lifts dark shadows around wheels/bogies (1.3-1.6 recommended)
SEND_MAX_WIDTH         = 1600   # Higher resolution so thin pipes & hoses stay crisp
SEND_JPEG_QUALITY      = 90

# 3 frames x (1 Full + 1 Brightened Underframe Zoom) = 6 high-detail images/call
BATCH_SIZE          = 3 if ENABLE_UNDERFRAME_ZOOM else 6
SAMPLE_INTERVAL_SEC = 0.5       # Faster capture catches brief 45° un-occluded wheel gaps
NO_MOTION_FLUSH_SEC = 2.5
SHARPNESS_MIN       = 40.0      # Slightly lower so fast-moving wheel frames aren't dropped
CAPTURE_FPS         = 10
LOG_MINOR_TARPAULIN = False     # Set True if you also want loose tarpaulin logged (no email)

OUTPUT_DIR = "screen_inspector_output"
ALERTS_DIR = os.path.join(OUTPUT_DIR, "alerts")
OFFLINE_QUEUE_DIR = os.path.join(OUTPUT_DIR, "offline_queue")
CSV_LOG = os.path.join(OUTPUT_DIR, "inspection_log.csv")
DEBUG_ZOOM_PREVIEW = os.path.join(OUTPUT_DIR, "debug_underframe_zoom.jpg")

os.makedirs(ALERTS_DIR, exist_ok=True)
os.makedirs(OFFLINE_QUEUE_DIR, exist_ok=True)

CSV_COLUMNS = [
    "Timestamp", "Source", "Category", "Severity", "Wagon_ID", "Details", "Snapshot_File", "Email_Status"
]

if not os.path.exists(CSV_LOG):
    with open(CSV_LOG, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(CSV_COLUMNS)

# Precomputed gamma lookup table for fast shadow lifting on CPU
_INV_GAMMA = 1.0 / max(0.1, UNDERFRAME_GAMMA)
GAMMA_LUT = np.array([((i / 255.0) ** _INV_GAMMA) * 255 for i in range(256)], dtype=np.uint8)


# =========================================================
# 2. STRUCTURED OUTPUT SCHEMA (EXACT DETECTION PROMPT)
# =========================================================
VALID_CATEGORIES = [
    "Derailment / Off-Track Wheel",
    "Train Parting / Uncoupling",
    "Track / Rail Abnormality",
    "OHE / Electrical Abnormality",
    "Fire / Smoke / Sparks",
    "Wheel / Bogie / Suspension Defect",
    "Open Door",
    "Partially Open Door",
    "Hanging Part (Underframe/Bogie)",
    "Hanging Part (Handbrake Wheel)",
    "Wagon Body Bulge / Structural Damage",
    "Tank Wagon Open Dome / Leakage",
    "Spilling / Shifted / Protruding Load",
    "Coupling / CBC / Buffer / Hose Defect",
    "Missing Tail Lamp / LV Board",
    #"Passenger Safety / Trespassing Hazard",
    "Other Safety Defect",
    "Loose Tarpaulin (Minor)",
]
VALID_SEVERITIES = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}


class FrameFinding(BaseModel):
    frame_index: int
    category: Literal[
        "Derailment / Off-Track Wheel",
        "Train Parting / Uncoupling",
        "Track / Rail Abnormality",
        "OHE / Electrical Abnormality",
        "Fire / Smoke / Sparks",
        "Wheel / Bogie / Suspension Defect",
        "Open Door",
        "Partially Open Door",
        "Hanging Part (Underframe/Bogie)",
        "Hanging Part (Handbrake Wheel)",
        "Wagon Body Bulge / Structural Damage",
        "Tank Wagon Open Dome / Leakage",
        "Spilling / Shifted / Protruding Load",
        "Coupling / CBC / Buffer / Hose Defect",
        "Missing Tail Lamp / LV Board",
        "Passenger Safety / Trespassing Hazard",
        "Other Safety Defect",
        "Loose Tarpaulin (Minor)",
    ]
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    wagon_id: str
    details: str


class BatchReport(BaseModel):
    findings: List[FrameFinding]


BATCH_PROMPT = """
You are an expert Indian Railways Rolling-In / Rolling-Out (TXR) & Track Safety Inspector analyzing sequential CCTV frames (numbered 1 to N) captured from a trackside / 45-degree oblique camera angle.
Each frame may include TWO images: the Full View AND a Brightened Wheel/Underframe Zoom crop showing dark underbody components clearly. Inspect BOTH images for every frame_index.

*** TOP PRIORITY — ULTRA-SENSITIVE CHECK FOR ALL MINOR & MAJOR HANGING PARTS (45° ANGLE) ***
Look closely along the ENTIRE bottom silhouette of every wagon/coach, inside every wheelset/bogie, and between coupled wagons:
- ANY pipe, tube, BP/FP air-brake hose, jumper cable, or flexible hose hanging down, dangling loose, rubbing/touching a wheel, hanging across a wheel face, or drooping close to the railhead/ballast (classify as 'Hanging Part (Underframe/Bogie)' or 'Coupling / CBC / Buffer / Hose Defect').
- ANY minor or thin hanging part: loose brake rigging, pull rod, brake beam, safety loop, chain, wire, rope, strap, cloth, empty-load device handle, or loose metal bracket protruding below the solebar or bogie frame.
- Because the camera is at a 45-degree angle, a dangling pipe or rod may partially overlap a wheel, axle box, or rail in perspective — trace the outline of EVERY wheel and bogie carefully to spot any foreign/loose linear pipe, hose, or hanging object.
- RULE: Never ignore a small or minor hanging pipe/hose/part. If anything looks even slightly loose, uncoupled, dangling, or resting abnormally on/near a wheel or underframe, ALWAYS FLAG IT.

Check EVERY frame carefully for ALL 16 safety-perspective abnormalities:
1. Derailment / Off-Track Wheel (CRITICAL): Any wheel off the railhead, bogie sunk into ballast/sleepers, wagon tilted/leaning abnormally or overturned, or heavy ballast dust cloud caused by derailed wheels dragging.
2. Train Parting / Uncoupling (CRITICAL): Abnormal separation/gap between coupled wagons or broken CBC coupler.
3. Track / Rail Abnormality (CRITICAL/HIGH): Visible rail fracture, buckled/misaligned track, ballast washout, or large obstructions on the track (boulders, fallen trees, vehicles, cattle).
4. OHE / Electrical Abnormality (CRITICAL/HIGH): Snapped or hanging overhead catenary wire, heavy continuous arcing/flashing at pantograph, or damaged/leaning OHE mast.
5. Fire / Smoke / Sparks (CRITICAL): Any smoke (hot axle/brake binding), fire, or sparks from wheels, underframe, or wagon body.
6. Wheel / Bogie / Suspension Defect (CRITICAL/HIGH): Locked/skidding wheels, missing or broken coil springs, collapsed bolster suspension, missing brake blocks, displaced/drooping brake beams, damaged/open axle box covers, or visible rim damage.
7. Open Door / Partially Open Door (HIGH): Any swung-open or ajar steel wagon door or flap (if only loose blue tarpaulin sticks out of a closed door, mark 'Loose Tarpaulin (Minor)', severity 'LOW').
8. Hanging Part (Underframe/Bogie) (HIGH): ANY minor or major loose pipe, hose, brake rigging, hanging chain, wire, strap, abnormal/hanging empty-load device handle, pull rod, or metal/rubber part hanging near a wheel, bogie, or beneath the wagon.
9. Hanging Part (Handbrake Wheel) (MEDIUM): Any cloth, plastic, wire, rope, or object wrapped around or hanging from the side handbrake wheel.
10. Wagon Body Bulge / Structural Damage (HIGH): Severely bowed-out side walls or bent stanchions on open wagons (BOXN/BOXNHL), torn/missing side panels, rusted-through holes, or lifted/loose roof sheets (BCN/BCNA).
11. Tank Wagon Open Dome / Leakage (CRITICAL/HIGH): Unlatched or open top dome covers/manhole lids or visible liquid/chemical leakage streaming down BTPN/BTAP tank wagon barrels.
12. Spilling / Shifted / Protruding Load (HIGH): Cargo/material sticking out beyond the wagon profile, leaning dangerously, or coal/ore/ballast visibly spilling over the top or leaking from bottom discharge doors (BOBRN/BOBYN).
13. Coupling / CBC / Buffer / Hose Defect (HIGH): Dangling/uncoupled air brake (BP/FP) pipe or hose swinging near a wheel or railhead, drooping CBC operating lever, or obvious unequal buffer/CBC height between coupled wagons.
14. Missing Tail Lamp / LV Board (HIGH): Only when the LAST vehicle/brake van of the train is clearly visible leaving the frame — flag if the LV (Last Vehicle) board in daylight or red flashing tail lamp at night is missing.
15. Passenger Safety / Trespassing Hazard (HIGH/CRITICAL): Open coach doors with footboard travelers, passengers on roofs/buffers, torn/damaged inter-coach vestibules, broken/missing window shutters, or persons trespassing on the track near a moving train.
16. Other Safety Defect (HIGH/MEDIUM): Any other abnormal railway safety hazard visible on the train or track.

For every flagged frame, specify the exact location (e.g., "Loose pipe hanging across front wheel of bogie"), read the stenciled Wagon/Coach ID if visible, or write 'Track/General' or 'Unreadable'.
If all frames are completely normal, return an empty findings list.
Respond ONLY with valid JSON: {"findings": [{"frame_index": 1, "category": "...", "severity": "HIGH", "wagon_id": "...", "details": "..."}]}
"""


# =========================================================
# 3. IMAGE ENHANCEMENT, PARSING & MULTI-PROVIDER ROUTER
# =========================================================
def enhance_underframe_zoom(frame_bgr: np.ndarray) -> np.ndarray:
    """Crops the wheel/underframe band, lifts dark shadows (Gamma+CLAHE), and sharpens thin pipes/hoses."""
    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 20, int(h * UNDERFRAME_Y_START)))
    y2 = max(y1 + 20, min(h, int(h * UNDERFRAME_Y_END)))
    crop = frame_bgr[y1:y2, :]

    lifted = cv2.LUT(crop, GAMMA_LUT)

    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.4)
    sharpened = cv2.addWeighted(enhanced, 1.45, blur, -0.45, 0)
    return sharpened


def encode_jpg(frame_bgr: np.ndarray, max_width: int = SEND_MAX_WIDTH, quality: int = SEND_JPEG_QUALITY) -> Optional[bytes]:
    h, w = frame_bgr.shape[:2]
    frame_send = cv2.resize(frame_bgr, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA) if w > max_width else frame_bgr
    ok, jpg = cv2.imencode(".jpg", frame_send, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return jpg.tobytes() if ok else None


def extract_json_text(raw: str) -> str:
    if not raw:
        raise ValueError("Empty AI response")
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start:end + 1]
    return cleaned


def normalize_category(raw_cat: str) -> str:
    if not raw_cat:
        return "Other Safety Defect"
    if raw_cat in VALID_CATEGORIES:
        return raw_cat
    low = raw_cat.lower()
    for valid in VALID_CATEGORIES:
        if low == valid.lower():
            return valid
    keyword_map = [
        ("derail", "Derailment / Off-Track Wheel"),
        ("parting", "Train Parting / Uncoupling"),
        ("uncoupl", "Train Parting / Uncoupling"),
        ("track", "Track / Rail Abnormality"),
        ("rail", "Track / Rail Abnormality"),
        ("ohe", "OHE / Electrical Abnormality"),
        ("pantograph", "OHE / Electrical Abnormality"),
        ("fire", "Fire / Smoke / Sparks"),
        ("smoke", "Fire / Smoke / Sparks"),
        ("spark", "Fire / Smoke / Sparks"),
        ("hot axle", "Fire / Smoke / Sparks"),
        ("handbrake", "Hanging Part (Handbrake Wheel)"),
        ("pipe", "Hanging Part (Underframe/Bogie)"),
        ("hanging", "Hanging Part (Underframe/Bogie)"),
        ("dangl", "Hanging Part (Underframe/Bogie)"),
        ("rigging", "Hanging Part (Underframe/Bogie)"),
        ("hose", "Coupling / CBC / Buffer / Hose Defect"),
        ("cbc", "Coupling / CBC / Buffer / Hose Defect"),
        ("coupl", "Coupling / CBC / Buffer / Hose Defect"),
        ("wheel", "Wheel / Bogie / Suspension Defect"),
        ("bogie", "Wheel / Bogie / Suspension Defect"),
        ("spring", "Wheel / Bogie / Suspension Defect"),
        ("axle", "Wheel / Bogie / Suspension Defect"),
        ("partial", "Partially Open Door"),
        ("ajar", "Partially Open Door"),
        ("door", "Open Door"),
        ("bulge", "Wagon Body Bulge / Structural Damage"),
        ("stanchion", "Wagon Body Bulge / Structural Damage"),
        ("tank", "Tank Wagon Open Dome / Leakage"),
        ("dome", "Tank Wagon Open Dome / Leakage"),
        ("leak", "Tank Wagon Open Dome / Leakage"),
        ("spill", "Spilling / Shifted / Protruding Load"),
        ("shift", "Spilling / Shifted / Protruding Load"),
        ("protrud", "Spilling / Shifted / Protruding Load"),
        ("lv", "Missing Tail Lamp / LV Board"),
        ("tail lamp", "Missing Tail Lamp / LV Board"),
        ("passenger", "Passenger Safety / Trespassing Hazard"),
        ("trespass", "Passenger Safety / Trespassing Hazard"),
        ("tarpaulin", "Loose Tarpaulin (Minor)"),
    ]
    for kw, mapped in keyword_map:
        if kw in low:
            return mapped
    return "Other Safety Defect"


def safe_parse_batch_report(raw_text: str) -> BatchReport:
    json_str = extract_json_text(raw_text)
    try:
        return BatchReport.model_validate_json(json_str)
    except Exception:
        data = json.loads(json_str)
        raw_list = data.get("findings", []) if isinstance(data, dict) else []
        cleaned = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            sev = str(item.get("severity", "HIGH")).upper()
            if sev not in VALID_SEVERITIES:
                sev = "HIGH"
            cleaned.append(
                FrameFinding(
                    frame_index=int(item.get("frame_index", 1)),
                    category=normalize_category(str(item.get("category", ""))),
                    severity=sev,
                    wagon_id=str(item.get("wagon_id", "Unreadable")),
                    details=str(item.get("details", "Safety abnormality detected")),
                )
            )
        return BatchReport(findings=cleaned)


class MultiProviderRouter:
    """Full-res + Underframe-Zoom waterfall: Gemini -> Groq -> Z.ai -> Ollama."""

    def __init__(self, log_fn):
        self.log_fn = log_fn
        self.cooldowns = {}
        self._lock = threading.Lock()

        self.gemini_client = (
            genai.Client(api_key=GEMINI_API_KEY)
            if GEMINI_API_KEY and "PASTE_" not in GEMINI_API_KEY and "YOUR_" not in GEMINI_API_KEY
            else None
        )
        self.groq_client = (
            OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL, timeout=25.0)
            if (OpenAI and GROQ_API_KEY) else None
        )
        self.zai_client = (
            OpenAI(api_key=ZAI_API_KEY, base_url=ZAI_BASE_URL, timeout=30.0)
            if (OpenAI and ZAI_API_KEY) else None
        )
        self.ollama_client = (
            OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL, timeout=60.0)
            if (OpenAI and ENABLE_OLLAMA_FALLBACK) else None
        )

    def has_any_provider(self) -> bool:
        return any([self.gemini_client, self.groq_client, self.zai_client, self.ollama_client])

    def _is_ready(self, key: str) -> bool:
        with self._lock:
            return time.time() >= self.cooldowns.get(key, 0.0)

    def _cooldown(self, key: str, err: Exception):
        msg = str(err).lower()
        wait = 600 if ("429" in msg or "quota" in msg or "resource_exhausted" in msg or "rate" in msg) else 45
        with self._lock:
            self.cooldowns[key] = time.time() + wait
        self.log_fn(f"  [Provider Cooldown] {key} paused {wait}s ({str(err)[:90]})")

    def _call_gemini(self, model_name: str, frame_pairs: List[Tuple[bytes, Optional[bytes]]]) -> BatchReport:
        contents = [BATCH_PROMPT]
        for idx, (full_jpg, zoom_jpg) in enumerate(frame_pairs, start=1):
            contents.append(f"Frame {idx} (Full View):")
            contents.append(types.Part.from_bytes(data=full_jpg, mime_type="image/jpeg"))
            if zoom_jpg is not None:
                contents.append(f"Frame {idx} (Brightened Wheel/Underframe Zoom):")
                contents.append(types.Part.from_bytes(data=zoom_jpg, mime_type="image/jpeg"))

        for attempt in range(2):
            try:
                resp = self.gemini_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=BatchReport,
                        temperature=0.1,
                    ),
                )
                return safe_parse_batch_report(resp.text)
            except Exception as e:
                err_s = str(e).lower()
                if "schema" in err_s or "json" in err_s or "unsupported" in err_s:
                    resp = self.gemini_client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(temperature=0.1),
                    )
                    return safe_parse_batch_report(resp.text)
                if ("503" in err_s or "unavailable" in err_s) and attempt == 0:
                    time.sleep(1.5)
                    continue
                raise

    def _call_openai_chunked(
        self, client_obj, model_name: str, frame_pairs: List[Tuple[bytes, Optional[bytes]]], max_frames_per_call: int
    ) -> BatchReport:
        all_findings: List[FrameFinding] = []
        for offset in range(0, len(frame_pairs), max_frames_per_call):
            chunk = frame_pairs[offset:offset + max_frames_per_call]
            content_parts = [{"type": "text", "text": BATCH_PROMPT}]
            for local_idx, (full_jpg, zoom_jpg) in enumerate(chunk, start=1):
                content_parts.append({"type": "text", "text": f"Frame {local_idx} (Full View):"})
                b64_full = base64.b64encode(full_jpg).decode("utf-8")
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_full}"}})
                if zoom_jpg is not None:
                    content_parts.append({"type": "text", "text": f"Frame {local_idx} (Brightened Wheel/Underframe Zoom):"})
                    b64_zoom = base64.b64encode(zoom_jpg).decode("utf-8")
                    content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_zoom}"}})

            kwargs = {
                "model": model_name,
                "messages": [{"role": "user", "content": content_parts}],
                "temperature": 0.1,
                "max_tokens": 900,
                "response_format": {"type": "json_object"},
            }
            try:
                resp = client_obj.chat.completions.create(**kwargs)
            except Exception as e:
                if "response_format" in str(e).lower():
                    kwargs.pop("response_format", None)
                    resp = client_obj.chat.completions.create(**kwargs)
                else:
                    raise

            chunk_report = safe_parse_batch_report(resp.choices[0].message.content or "")
            for finding in chunk_report.findings:
                if 1 <= finding.frame_index <= len(chunk):
                    finding.frame_index = offset + finding.frame_index
                    all_findings.append(finding)

        return BatchReport(findings=all_findings)

    def inspect_batch(self, frame_pairs: List[Tuple[bytes, Optional[bytes]]]) -> Tuple[BatchReport, str]:
        last_err = None

        if self.gemini_client:
            for model_name in MODEL_FALLBACK_LIST:
                key = f"GEMINI:{model_name}"
                if not self._is_ready(key):
                    continue
                try:
                    return self._call_gemini(model_name, frame_pairs), key
                except Exception as e:
                    last_err = e
                    self._cooldown(key, e)

        if self.groq_client:
            key = f"GROQ:{GROQ_MODEL}"
            if self._is_ready(key):
                try:
                    max_f = 1 if ENABLE_UNDERFRAME_ZOOM else 3
                    return self._call_openai_chunked(self.groq_client, GROQ_MODEL, frame_pairs, max_frames_per_call=max_f), key
                except Exception as e:
                    last_err = e
                    self._cooldown(key, e)

        if self.zai_client:
            key = f"ZAI:{ZAI_MODEL}"
            if self._is_ready(key):
                try:
                    max_f = 3 if ENABLE_UNDERFRAME_ZOOM else 6
                    return self._call_openai_chunked(self.zai_client, ZAI_MODEL, frame_pairs, max_frames_per_call=max_f), key
                except Exception as e:
                    last_err = e
                    self._cooldown(key, e)

        if self.ollama_client:
            key = f"OLLAMA:{OLLAMA_MODEL}"
            if self._is_ready(key):
                try:
                    return self._call_openai_chunked(self.ollama_client, OLLAMA_MODEL, frame_pairs, max_frames_per_call=1), key
                except Exception as e:
                    last_err = e
                    self._cooldown(key, e)

        raise RuntimeError(f"All providers busy or unavailable. Last error: {last_err}")


# =========================================================
# 4. PERSISTENT CLOUD ENGINE STATE (@st.cache_resource)
# =========================================================
@st.cache_resource
def get_live_engine():
    console_lines = []
    console_lock = threading.Lock()

    def write_console(msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        with console_lock:
            console_lines.append(f"[{ts}] {msg}")
            if len(console_lines) > 250:
                del console_lines[:-250]

    state = {
        "router": MultiProviderRouter(write_console),
        "batch_queue": queue.Queue(maxsize=25),
        "csv_lock": threading.Lock(),
        "email_lock": threading.Lock(),
        "email_cooldown": {},
        "frame_lock": threading.Lock(),
        "latest_full_jpg": None,
        "latest_zoom_jpg": None,
        "is_running": False,
        "active_source": "Idle",
        "stop_event": threading.Event(),
        "console_lines": console_lines,
        "console_lock": console_lock,
        "write_console": write_console,
    }

    def ai_worker():
        saved_debug_zoom = False
        bq = state["batch_queue"]
        rtr = state["router"]

        while True:
            batch = bq.get()
            if batch is None:
                bq.task_done()
                break

            if not rtr.has_any_provider():
                for ts_label, frame in batch:
                    cv2.imwrite(os.path.join(OFFLINE_QUEUE_DIR, f"offline_{ts_label}.jpg"), frame)
                bq.task_done()
                continue

            frame_pairs: List[Tuple[bytes, Optional[bytes]]] = []
            valid_batch = []

            for ts_label, frame in batch:
                full_jpg = encode_jpg(frame, max_width=SEND_MAX_WIDTH, quality=SEND_JPEG_QUALITY)
                if full_jpg is None:
                    continue

                zoom_jpg = None
                if ENABLE_UNDERFRAME_ZOOM:
                    zoom_img = enhance_underframe_zoom(frame)
                    if not saved_debug_zoom:
                        cv2.imwrite(DEBUG_ZOOM_PREVIEW, zoom_img)
                        saved_debug_zoom = True
                        write_console(f"[Debug] Saved sample brightened wheel/underframe view -> {DEBUG_ZOOM_PREVIEW}")
                    zoom_jpg = encode_jpg(zoom_img, max_width=SEND_MAX_WIDTH, quality=92)

                frame_pairs.append((full_jpg, zoom_jpg))
                valid_batch.append((ts_label, frame))

            if not frame_pairs:
                bq.task_done()
                continue

            try:
                mode_tag = "Full + Brightened Wheel Zoom" if ENABLE_UNDERFRAME_ZOOM else "Full View"
                write_console(f"[AI Worker] Inspecting {len(valid_batch)} frames ({mode_tag})...")
                report, used_engine = rtr.inspect_batch(frame_pairs)
                if report.findings:
                    for f in report.findings:
                        if 1 <= f.frame_index <= len(valid_batch):
                            _, target_frame = valid_batch[f.frame_index - 1]
                            log_alert(used_engine, f.category, f.severity, f.wagon_id, f.details, target_frame)
                else:
                    write_console(f"[AI Worker] Batch of {len(valid_batch)} frames ({used_engine}) -> All Clear.")
            except Exception as e:
                write_console(f"[AI Worker Fallback] All providers busy ({e}). Saved batch to offline_queue/.")
                for ts_label, frame in valid_batch:
                    cv2.imwrite(os.path.join(OFFLINE_QUEUE_DIR, f"fallback_{ts_label}.jpg"), frame)

            bq.task_done()

    threading.Thread(target=ai_worker, daemon=True).start()
    write_console("System initialized — Ready for live CCTV video, RTSP stream, or browser camera.")
    return state


ENGINE = get_live_engine()


# =========================================================
# 5. EMAIL SENDER, ALERT LOGGER & OFFLINE SPARK DETECTOR
# =========================================================
def update_csv_email_status(snap_name: str, status_text: str):
    with ENGINE["csv_lock"]:
        if not os.path.exists(CSV_LOG):
            return
        with open(CSV_LOG, "r", newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        if not reader:
            return
        header = reader[0]
        if "Email_Status" not in header:
            header.append("Email_Status")
        status_idx = header.index("Email_Status")
        snap_idx = header.index("Snapshot_File")
        rows = [header]
        for r in reader[1:]:
            while len(r) < len(header):
                r.append("Logged")
            if r[snap_idx] == snap_name:
                r[status_idx] = status_text
            rows.append(r)
        with open(CSV_LOG, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)


def send_email_alert_async(category, severity, wagon_id, details, snap_path, timestamp_str):
    def _send():
        snap_name = os.path.basename(snap_path)
        msg = EmailMessage()
        prefix = "URGENT EMERGENCY" if severity == "CRITICAL" else f"{severity} SAFETY ALERT"
        msg["Subject"] = f"[{prefix}] {category} - {wagon_id}"
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECIPIENT_EMAIL

        body = (
            f"Automated Railway CCTV Safety & Abnormality Alert\n"
            f"=================================================\n"
            f"Time        : {timestamp_str}\n"
            f"Severity    : {severity}\n"
            f"Abnormality : {category}\n"
            f"Wagon / Loc : {wagon_id}\n"
            f"Details     : {details}\n\n"
            f"Annotated CCTV snapshot is attached for immediate verification."
        )
        msg.set_content(body)

        if os.path.exists(snap_path):
            with open(snap_path, "rb") as img_f:
                msg.add_attachment(
                    img_f.read(),
                    maintype="image",
                    subtype="jpeg",
                    filename=snap_name,
                )

        app_pwd = SENDER_APP_PASSWORD.replace(" ", "")
        last_err = None
        for port, mode in [(465, "SSL"), (587, "TLS")]:
            try:
                if mode == "SSL":
                    with smtplib.SMTP_SSL("smtp.gmail.com", port, timeout=15) as smtp:
                        smtp.login(SENDER_EMAIL, app_pwd)
                        smtp.send_message(msg)
                else:
                    with smtplib.SMTP("smtp.gmail.com", port, timeout=15) as smtp:
                        smtp.starttls()
                        smtp.login(SENDER_EMAIL, app_pwd)
                        smtp.send_message(msg)
                ENGINE["write_console"](f"  [EMAIL SENT] {category} ({wagon_id}) -> {RECIPIENT_EMAIL} (Port {port})")
                update_csv_email_status(snap_name, f"Sent -> {RECIPIENT_EMAIL} (Port {port})")
                return
            except Exception as e:
                last_err = e

        ENGINE["write_console"](f"  [EMAIL ERROR] Both Port 465 & 587 failed: {last_err}")
        update_csv_email_status(snap_name, f"Failed: {str(last_err)[:45]}")

    threading.Thread(target=_send, daemon=True).start()


def maybe_trigger_email(category, severity, wagon_id, details, snap_path, timestamp_str) -> str:
    if not EMAIL_ENABLED or category not in EMAIL_TRIGGER_CATEGORIES:
        return "Not Triggered (Rule)"
    if not SENDER_APP_PASSWORD or "your_email" in SENDER_EMAIL or "xxxx" in SENDER_APP_PASSWORD:
        ENGINE["write_console"]("  [EMAIL SKIPPED] Configure SENDER_EMAIL and SENDER_APP_PASSWORD in Streamlit Secrets.")
        return "Skipped (No App Password)"

    now = time.time()
    cooldown = 5 if severity == "CRITICAL" else EMAIL_COOLDOWN_SEC
    dedup_key = f"{category}_{wagon_id.strip().upper()}"
    with ENGINE["email_lock"]:
        if (now - ENGINE["email_cooldown"].get(dedup_key, 0)) < cooldown:
            return "Cooldown Suppressed"
        ENGINE["email_cooldown"][dedup_key] = now

    send_email_alert_async(category, severity, wagon_id, details, snap_path, timestamp_str)
    return f"Sending -> {RECIPIENT_EMAIL}"


def log_alert(source, category, severity, wagon_id, details, frame_bgr):
    if category == "Loose Tarpaulin (Minor)" and not LOG_MINOR_TARPAULIN:
        return

    now_dt = datetime.now()
    timestamp_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    ts_file = now_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    safe_cat = category.replace(" ", "_").replace("/", "-")
    snap_name = f"{ts_file}_{safe_cat}.jpg"
    snap_path = os.path.join(ALERTS_DIR, snap_name)

    annotated = frame_bgr.copy()
    cv2.putText(annotated, f"[{severity}] {category} | {wagon_id}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    cv2.imwrite(snap_path, annotated)

    email_status = maybe_trigger_email(category, severity, wagon_id, details, snap_path, timestamp_str)

    with ENGINE["csv_lock"]:
        with open(CSV_LOG, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                timestamp_str, source, category, severity, wagon_id, details, snap_name, email_status
            ])
    ENGINE["write_console"](f"  >>> [{source} | {severity}] {category} | ID: {wagon_id} | {details}")


def detect_local_sparks(frame_bgr):
    """Offline night/low-light wheel spark detector."""
    h = frame_bgr.shape[0]
    lower_roi = frame_bgr[int(h * 0.65):int(h * 0.95), :]
    gray = cv2.cvtColor(lower_roi, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) > 75:
        return False
    hsv = cv2.cvtColor(lower_roi, cv2.COLOR_BGR2HSV)
    spark_mask = cv2.inRange(hsv, (10, 150, 245), (35, 255, 255))
    return cv2.countNonZero(spark_mask) > 120


def is_sharp(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= SHARPNESS_MIN


# =========================================================
# 6. LIVE STREAM / VIDEO MONITORING LOOP (CLOUD BACKEND)
# =========================================================
def run_live_stream_monitor(source: str, label: str, is_temp_file: bool = False, realtime_pace: bool = True):
    ENGINE["is_running"] = True
    ENGINE["active_source"] = label
    ENGINE["stop_event"].clear()
    write_console = ENGINE["write_console"]
    bq = ENGINE["batch_queue"]

    if not ENGINE["router"].has_any_provider():
        write_console("WARNING: No API key configured in Streamlit Secrets! Running in OFFLINE-ONLY mode.")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        write_console(f"[Error] Could not open video/stream source: {label}")
        ENGINE["is_running"] = False
        ENGINE["active_source"] = "Idle"
        if is_temp_file and os.path.exists(source):
            os.remove(source)
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    effective_fps = src_fps if (src_fps and 1 <= src_fps <= 60) else CAPTURE_FPS
    frame_delay = (1.0 / effective_fps) if realtime_pace else (1.0 / CAPTURE_FPS)

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=False)
    current_batch = []
    last_sample_t = 0.0
    last_motion_t = time.time()
    last_spark_t = 0.0
    last_preview_t = 0.0

    write_console(f"LIVE: Monitoring '{label}' for ALL defects & minor hanging parts (45-deg Wheel Zoom ON)!")

    try:
        while not ENGINE["stop_event"].is_set():
            loop_start = time.time()
            ok, frame = cap.read()
            if not ok:
                write_console(f"Stream/video ended: {label}")
                break

            if (loop_start - last_preview_t) >= 0.33:
                last_preview_t = loop_start
                full_prev = encode_jpg(frame, max_width=960, quality=75)
                zoom_prev = encode_jpg(enhance_underframe_zoom(frame), max_width=960, quality=75) if ENABLE_UNDERFRAME_ZOOM else None
                with ENGINE["frame_lock"]:
                    ENGINE["latest_full_jpg"] = full_prev
                    ENGINE["latest_zoom_jpg"] = zoom_prev

            fg_mask = bg_sub.apply(frame)
            motion_ratio = cv2.countNonZero(fg_mask) / (frame.shape[0] * frame.shape[1])

            if motion_ratio > 0.015:
                last_motion_t = loop_start

                if detect_local_sparks(frame) and (loop_start - last_spark_t) > 2.0:
                    last_spark_t = loop_start
                    log_alert(
                        "LOCAL-OPENCV", "Fire / Smoke / Sparks", "CRITICAL",
                        "Check Snapshot", "Bright wheel spark detected offline", frame
                    )

                if (loop_start - last_sample_t) >= SAMPLE_INTERVAL_SEC and is_sharp(frame):
                    last_sample_t = loop_start
                    ts_label = datetime.now().strftime("%H%M%S_%f")[:-3]
                    current_batch.append((ts_label, frame.copy()))
                    write_console(f"[Captured] Frame {len(current_batch)}/{BATCH_SIZE}")

                    if len(current_batch) >= BATCH_SIZE:
                        if not bq.full():
                            bq.put(current_batch)
                        current_batch = []
            else:
                if len(current_batch) > 0 and (loop_start - last_motion_t) >= NO_MOTION_FLUSH_SEC:
                    if not bq.full():
                        bq.put(current_batch)
                    current_batch = []

            elapsed = time.time() - loop_start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)
    finally:
        if current_batch and not bq.full():
            bq.put(current_batch)
        cap.release()
        if is_temp_file and os.path.exists(source):
            os.remove(source)
        ENGINE["is_running"] = False
        ENGINE["active_source"] = "Idle"
        write_console(f"Stopped monitoring '{label}'. Remaining queued batches are finishing.")


# =========================================================
# 7. EXCEL EXPORT & DATA LOADERS
# =========================================================
def load_csv_df() -> pd.DataFrame:
    with ENGINE["csv_lock"]:
        if not os.path.exists(CSV_LOG):
            return pd.DataFrame(columns=CSV_COLUMNS)
        df = pd.read_csv(CSV_LOG)
        for col in CSV_COLUMNS:
            if col not in df.columns:
                df[col] = "Logged" if col == "Email_Status" else ""
        return df[CSV_COLUMNS]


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
# 8. STREAMLIT LIVE MONITORING DASHBOARD UI
# =========================================================
if "ack_snaps" not in st.session_state:
    st.session_state["ack_snaps"] = set()
if "last_cam_hash" not in st.session_state:
    st.session_state["last_cam_hash"] = None

st.title("🚆 Indian Railways TXR & Track Live Defect Monitor")
st.caption("45° Oblique Underframe/Bogie AI Safety Inspector • Live Video Feed, Snapshots, Excel Export & Gmail Alerts")

with st.sidebar:
    st.header("📡 Live Monitoring Source")

    if not ENGINE["router"].has_any_provider():
        st.warning("⚠️ Add `GEMINI_API_KEY` in Streamlit App Settings → Secrets.")

    source_mode = st.radio(
        "Select Input Mode",
        ["Live CCTV Video File", "Live RTSP / HTTP Camera URL", "Live Browser / Phone Camera"],
    )

    vid_file = None
    rtsp_input = ""
    cam_photo = None
    realtime_sim = True

    if source_mode == "Live CCTV Video File":
        vid_file = st.file_uploader("Upload CCTV Recording (.mp4, .avi, .mkv)", type=["mp4", "avi", "mkv"])
        realtime_sim = st.checkbox("Real-time CCTV playback speed", value=True)

    elif source_mode == "Live RTSP / HTTP Camera URL":
        rtsp_input = st.text_input("Camera Stream URL", placeholder="rtsp://user:pass@ip:554/stream")

    else:
        cam_photo = st.camera_input("Capture Frame from Camera")

    # ALWAYS-VISIBLE START / STOP BUTTONS
    if not ENGINE["is_running"]:
        if st.button("▶ Start Live Monitoring", type="primary", width="stretch"):
            if source_mode == "Live CCTV Video File":
                if vid_file is None:
                    st.error("Please upload a CCTV video file above first.")
                else:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    tmp.write(vid_file.read())
                    tmp.close()
                    threading.Thread(
                        target=run_live_stream_monitor,
                        args=(tmp.name, vid_file.name, True, realtime_sim),
                        daemon=True,
                    ).start()
                    st.rerun()

            elif source_mode == "Live RTSP / HTTP Camera URL":
                if not rtsp_input.strip():
                    st.error("Please paste your RTSP / HTTP camera URL above first.")
                else:
                    threading.Thread(
                        target=run_live_stream_monitor,
                        args=(rtsp_input.strip(), rtsp_input.strip(), False, False),
                        daemon=True,
                    ).start()
                    st.rerun()

            else:
                if cam_photo is None:
                    st.error("Click 'Take Photo' on the camera widget above first.")
                else:
                    raw_bytes = cam_photo.getvalue()
                    cam_frame = cv2.imdecode(np.asarray(bytearray(raw_bytes), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if cam_frame is not None:
                        with ENGINE["frame_lock"]:
                            ENGINE["latest_full_jpg"] = encode_jpg(cam_frame, max_width=960, quality=80)
                            ENGINE["latest_zoom_jpg"] = encode_jpg(enhance_underframe_zoom(cam_frame), max_width=960, quality=80)
                        if not ENGINE["batch_queue"].full():
                            ENGINE["batch_queue"].put([(datetime.now().strftime("%H%M%S_%f")[:-3], cam_frame)])
                            ENGINE["write_console"]("[Camera] Sent live camera frame to AI Worker.")
                            st.success("Camera frame sent for inspection!")
    else:
        if st.button("⏹ Stop Live Monitoring", type="primary", width="stretch"):
            ENGINE["stop_event"].set()
            st.rerun()

    # Automatically inspect whenever a new photo is snapped in Browser Camera mode
    if source_mode == "Live Browser / Phone Camera" and cam_photo is not None:
        raw_bytes = cam_photo.getvalue()
        img_hash = hash(raw_bytes)
        if img_hash != st.session_state["last_cam_hash"]:
            st.session_state["last_cam_hash"] = img_hash
            cam_frame = cv2.imdecode(np.asarray(bytearray(raw_bytes), dtype=np.uint8), cv2.IMREAD_COLOR)
            if cam_frame is not None:
                with ENGINE["frame_lock"]:
                    ENGINE["latest_full_jpg"] = encode_jpg(cam_frame, max_width=960, quality=80)
                    ENGINE["latest_zoom_jpg"] = encode_jpg(enhance_underframe_zoom(cam_frame), max_width=960, quality=80)
                if not ENGINE["batch_queue"].full():
                    ENGINE["batch_queue"].put([(datetime.now().strftime("%H%M%S_%f")[:-3], cam_frame)])
                    ENGINE["write_console"]("[Camera] Auto-inspected captured frame.")

    st.divider()
    st.header("🎛️ Dashboard Filters")
    auto_refresh = st.toggle("Live Auto-Refresh (2s)", value=True)
    sev_filter = st.multiselect(
        "Filter Severity",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
    )
    search_text = st.text_input("Search Wagon ID / Details", placeholder="e.g. pipe, door, BOXN...")


@st.fragment(run_every=2 if auto_refresh else None)
def render_live_dashboard():
    df = load_csv_df()

    # --- Status Banner ---
    if ENGINE["is_running"]:
        st.success(f"🟢 **LIVE MONITORING ACTIVE:** `{ENGINE['active_source']}`")
    else:
        st.info("⚪ **STANDBY:** Upload a CCTV video or enter an RTSP URL in the left sidebar, then click **▶ Start Live Monitoring**.")

    # --- Immediate Action Banner for Latest Unacknowledged CRITICAL / HIGH Defect ---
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
                        f"**Wagon / Location:** `{top['Wagon_ID']}` • **Detected:** `{top['Timestamp']}`\n\n"
                        f"**Details:** {top['Details']} • **Email:** `{top['Email_Status']}`"
                    )
                with c2:
                    snap_path = os.path.join(ALERTS_DIR, str(top["Snapshot_File"]))
                    if os.path.exists(snap_path):
                        st.image(snap_path, width="stretch")
                    if st.button("✅ Acknowledge Action", key=f"ack_{top['Snapshot_File']}", width="stretch"):
                        st.session_state["ack_snaps"].add(top["Snapshot_File"])
                        st.rerun()

    # --- KPIs ---
    total = len(df)
    crit = int((df["Severity"] == "CRITICAL").sum()) if not df.empty else 0
    high = int((df["Severity"] == "HIGH").sum()) if not df.empty else 0
    emailed = int(df["Email_Status"].astype(str).str.contains("Sent", case=False).sum()) if not df.empty else 0
    top_defect = df["Category"].mode()[0] if not df.empty else "None"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Defects", total)
    k2.metric("CRITICAL", crit)
    k3.metric("HIGH Severity", high)
    k4.metric("Emails Sent", emailed)
    k5.metric("Top Defect Type", top_defect)

    # Filter DataFrame (newest first)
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

    # --- 5 Tabs: Live Monitor | Snapshots | Excel | Emails | Live Console ---
    t_live, t_snaps, t_excel, t_email, t_console = st.tabs([
        "🎥 Live Monitor Feed",
        "📸 Captured Defect Snapshots",
        "📊 CSV & Excel Report",
        "📧 Email Alerts",
        "🖥️ Live Console Output",
    ])

    with t_live:
        with ENGINE["frame_lock"]:
            full_jpg = ENGINE["latest_full_jpg"]
            zoom_jpg = ENGINE["latest_zoom_jpg"]

        if full_jpg is None:
            st.info("Live CCTV feed and 45° Brightened Wheel/Underframe Zoom will appear here once monitoring starts.")
        else:
            v1, v2 = st.columns(2)
            with v1:
                st.subheader("Full Trackside CCTV View")
                st.image(full_jpg, width="stretch")
            with v2:
                st.subheader("45° Brightened Wheel / Underframe Zoom")
                if zoom_jpg is not None:
                    st.image(zoom_jpg, width="stretch")

    with t_snaps:
        if view_df.empty:
            st.info("No defects captured yet.")
        else:
            cols = st.columns(3)
            for i, (_, row) in enumerate(view_df.iterrows()):
                with cols[i % 3]:
                    with st.container(border=True):
                        sev = str(row["Severity"])
                        icon = "🔴" if sev == "CRITICAL" else ("🟠" if sev == "HIGH" else "🟡")
                        st.markdown(f"**{icon} [{sev}] {row['Category']}**")
                        st.caption(f"🕒 {row['Timestamp']} • 🚃 `{row['Wagon_ID']}`")
                        snap_path = os.path.join(ALERTS_DIR, str(row["Snapshot_File"]))
                        if os.path.exists(snap_path):
                            st.image(snap_path, width="stretch")
                        st.write(row["Details"])
                        st.caption(f"📧 `{row['Email_Status']}` | 🤖 `{row['Source']}`")

    with t_excel:
        h1, h2 = st.columns([3, 1])
        with h1:
            st.subheader("Defect Inspection Log (`inspection_log.csv`)")
        with h2:
            st.download_button(
                "📥 Download Excel (.xlsx)",
                data=to_excel_bytes(view_df if not view_df.empty else df),
                file_name=f"railway_defects_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        st.dataframe(view_df, width="stretch", hide_index=True)

    with t_email:
        st.subheader("Automated Email Dispatch Log")
        if df.empty:
            st.info("No emails triggered yet.")
        else:
            st.dataframe(
                view_df[["Timestamp", "Severity", "Category", "Wagon_ID", "Email_Status", "Snapshot_File"]],
                width="stretch",
                hide_index=True,
            )

    with t_console:
        st.subheader("Live Inspector Console Output")
        with ENGINE["console_lock"]:
            log_text = "\n".join(ENGINE["console_lines"])
        st.code(log_text or "Waiting for logs...", language="log")


render_live_dashboard()
