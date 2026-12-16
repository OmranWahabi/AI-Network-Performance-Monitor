"""
Network Anomaly Detector - Streamlit Dashboard

Run with:

    python -m streamlit run app.py
"""

import os
import subprocess
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from src.features import FEATURE_COLS


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"

DATA_WITH_PRED = (
    DATA_DIR / "network_metrics_with_predictions.csv"
)

SYNTHETIC_FILE = (
    DATA_DIR / "network_metrics.csv"
)

REALTIME_DIR = (
    DATA_DIR / "realtime"
)

REALTIME_FILE = (
    REALTIME_DIR / "realtime_metrics.csv"
)

MONITOR_SCRIPT = (
    ROOT / "src" / "network_monitor.py"
)

MONITOR_LOG = (
    REALTIME_DIR / "monitor.log"
)


# Dashboard refresh
REFRESH_SECONDS = 5


# Network configuration
NETWORK_INTERFACE = "Wi-Fi"
NETWORK_HOST = "1.1.1.1"
MONITOR_INTERVAL = "5"


# Maximum anomaly records shown
MAX_ANOMALY_ROWS = 100


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Network Anomaly Detector",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    h1 {
        font-size: 2rem !important;
        margin-bottom: 0.15rem !important;
    }

    h2 {
        font-size: 1.35rem !important;
    }

    h3 {
        font-size: 1.05rem !important;
    }

    p {
        font-size: 0.88rem;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.75rem !important;
    }

    section[data-testid="stSidebar"] {
        width: 280px !important;
    }

    [data-testid="stDataFrame"] {
        font-size: 0.78rem;
    }

    .stButton button {
        font-size: 0.85rem;
    }

    .stDownloadButton button {
        font-size: 0.85rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TITLE
# ============================================================

st.title("Network Anomaly Detector")

st.caption(
    "Real-Time Network Monitoring and Anomaly Analysis"
)


# ============================================================
# SESSION STATE
# ============================================================

if "monitor_process" not in st.session_state:
    st.session_state.monitor_process = None

if "monitor_started" not in st.session_state:
    st.session_state.monitor_started = False


# ============================================================
# MONITOR STATUS
# ============================================================

def monitor_is_running():

    process = st.session_state.monitor_process

    if process is None:
        return False

    return process.poll() is None


# ============================================================
# START MONITOR
# ============================================================

def start_monitor():

    if monitor_is_running():
        return True

    if not MONITOR_SCRIPT.exists():

        st.error(
            "Network monitoring service could not be started."
        )

        return False

    REALTIME_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        # ----------------------------------------------------
        # Internal log
        #
        # The log is kept internally but NEVER shown
        # in the Streamlit interface.
        # ----------------------------------------------------

        log_file = open(
            MONITOR_LOG,
            "a",
            encoding="utf-8",
        )

        log_file.write("\n\n")
        log_file.write("=" * 80)
        log_file.write("\n")

        log_file.write(
            f"Monitor started: "
            f"{datetime.now().isoformat()}\n"
        )

        log_file.write(
            f"Interface: {NETWORK_INTERFACE}\n"
        )

        log_file.write(
            f"Host: {NETWORK_HOST}\n"
        )

        log_file.write("=" * 80)
        log_file.write("\n")

        log_file.flush()

        # ----------------------------------------------------
        # Windows process
        # ----------------------------------------------------

        creationflags = 0

        if os.name == "nt":
            creationflags = (
                subprocess.CREATE_NEW_PROCESS_GROUP
            )

        # ----------------------------------------------------
        # Start network monitor
        # ----------------------------------------------------

        process = subprocess.Popen(
            [
                sys.executable,
                str(MONITOR_SCRIPT),

                "--interval",
                MONITOR_INTERVAL,

                "--host",
                NETWORK_HOST,

                "--iface",
                NETWORK_INTERFACE,
            ],

            cwd=str(ROOT),

            stdout=log_file,
            stderr=subprocess.STDOUT,

            creationflags=creationflags,
        )

        st.session_state.monitor_process = process
        st.session_state.monitor_started = True

        return True

    except Exception as exc:

        st.error(
            "Could not start network monitoring."
        )

        st.exception(exc)

        return False


# ============================================================
# STOP MONITOR
# ============================================================

def stop_monitor():

    process = st.session_state.monitor_process

    if process is None:
        return

    try:

        if process.poll() is None:

            process.terminate()

            try:

                process.wait(timeout=5)

            except subprocess.TimeoutExpired:

                process.kill()

                process.wait(timeout=2)

    except Exception:

        pass

    finally:

        st.session_state.monitor_process = None
        st.session_state.monitor_started = False


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Dashboard")


mode = st.sidebar.radio(
    "Mode",
    [
        "Synthetic Dataset",
        "Real-time Monitoring",
    ],
)


# IMPORTANT:
# auto_refresh is defined BEFORE render_dashboard().
auto_refresh = st.sidebar.checkbox(
    "Auto-refresh",
    value=True,
)


# ============================================================
# REAL-TIME CONTROLS
# ============================================================

if mode == "Real-time Monitoring":

    st.sidebar.markdown("---")

    st.sidebar.subheader(
        "Network Monitor"
    )

    st.sidebar.caption(
        f"Interface: {NETWORK_INTERFACE}"
    )

    st.sidebar.caption(
        f"Test host: {NETWORK_HOST}"
    )

    # --------------------------------------------------------
    # RUNNING
    # --------------------------------------------------------

    if monitor_is_running():

        st.sidebar.success(
            "🟢 Monitoring is running"
        )

        if st.sidebar.button(
            "🔴 Stop Monitoring",
            use_container_width=True,
        ):

            stop_monitor()

            st.rerun()

    # --------------------------------------------------------
    # STOPPED
    # --------------------------------------------------------

    else:

        st.sidebar.warning(
            "⚪ Monitoring is stopped"
        )

        if st.sidebar.button(
            "🟢 Start Monitoring",
            use_container_width=True,
        ):

            if start_monitor():

                st.rerun()


# ============================================================
# LOAD DATA
# ============================================================

def load_data_for_mode(selected_mode):

    # ========================================================
    # SYNTHETIC DATASET
    # ========================================================

    if selected_mode == "Synthetic Dataset":

        if not DATA_WITH_PRED.exists():

            if not SYNTHETIC_FILE.exists():

                st.error(
                    "Synthetic dataset not found."
                )

                st.code(
                    "python src/generate_data.py"
                )

                return None

            st.info(
                "Generating synthetic predictions..."
            )

            try:

                import src.model as model

                model.train_model()

            except Exception as exc:

                st.error(
                    "Error while training the model."
                )

                st.exception(exc)

                return None

        path = DATA_WITH_PRED

    # ========================================================
    # REAL-TIME
    # ========================================================

    else:

        path = REALTIME_FILE

        # ----------------------------------------------------
        # Start monitor automatically
        # ----------------------------------------------------

        if not monitor_is_running():

            if not st.session_state.monitor_started:

                start_monitor()

        # ----------------------------------------------------
        # No realtime file yet
        # ----------------------------------------------------

        if not path.exists():

            st.info(
                "Waiting for real-time network data..."
            )

            st.write(
                "The network monitor is collecting "
                "network samples."
            )

            return None

    # ========================================================
    # READ CSV
    # ========================================================

    try:

        df = pd.read_csv(
            path,
            parse_dates=["timestamp"],
        )

    except pd.errors.EmptyDataError:

        return None

    except Exception as exc:

        st.error(
            "Could not read the network data."
        )

        st.exception(exc)

        return None

    # ========================================================
    # REAL-TIME INTERFACE FILTER
    # ========================================================

    if (
        selected_mode == "Real-time Monitoring"
        and "active_interface" in df.columns
    ):

        # Normalize interface names

        df["active_interface"] = (
            df["active_interface"]
            .astype(str)
            .str.strip()
        )

        # Keep ONLY Wi-Fi

        filtered = df[
            df["active_interface"]
            .str.lower()
            == NETWORK_INTERFACE.lower()
        ].copy()

        # If Wi-Fi data exists, use it.
        #
        # This prevents old records such as:
        #
        # Loopback Pseudo-Interface 1
        #
        # from appearing in the dashboard.

        if not filtered.empty:

            df = filtered

    return df


# ============================================================
# PREPARE DATAFRAME
# ============================================================

def prepare_dataframe(df):

    if df is None:
        return None

    if df.empty:
        return df

    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    if "timestamp" in df.columns:

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
        )

        df = df.dropna(
            subset=["timestamp"]
        )

        df = df.sort_values(
            "timestamp"
        )

    # --------------------------------------------------------
    # Prediction compatibility
    # --------------------------------------------------------

    if (
        "prediction" not in df.columns
        and "predicted_anomaly" in df.columns
    ):

        df["prediction"] = pd.to_numeric(
            df["predicted_anomaly"],
            errors="coerce",
        )

    # --------------------------------------------------------
    # Numeric columns
    # --------------------------------------------------------

    numeric_columns = [

        "prediction",

        "anomaly_score",

        "latency_ms",

        "packet_loss_pct",

        "throughput_tx_mbps",

        "throughput_rx_mbps",

        "packets_sent_rate",

        "packets_recv_rate",

        "bytes_sent_rate",

        "bytes_recv_rate",

        "packets_sent",

        "packets_recv",

        "bytes_sent",

        "bytes_recv",

        "errors_in",

        "errors_out",

        "drop_in",

        "drop_out",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    return df


# ============================================================
# FRIENDLY REASON
# ============================================================

def friendly_reason(reason):

    if pd.isna(reason):
        return "Unknown"

    reason = str(reason)

    reason_map = {

        "HIGH_LATENCY":
            "High latency",

        "HIGH_PACKET_LOSS":
            "High packet loss",

        "PERSISTENT_ANOMALY":
            "Persistent network anomaly",

        "NORMAL":
            "Normal network behavior",
    }

    return reason_map.get(
        reason,
        reason.replace(
            "_",
            " "
        ).title(),
    )


# ============================================================
# PDF WATERMARK
# ============================================================

def add_pdf_watermark(
    canvas,
    document,
):

    width, height = landscape(A4)

    # --------------------------------------------------------
    # WATERMARK
    # --------------------------------------------------------

    canvas.saveState()

    canvas.setFillColor(
        colors.Color(
            0.65,
            0.65,
            0.65,
            alpha=0.15,
        )
    )

    canvas.setFont(
        "Helvetica",
        25,
    )

    canvas.translate(
        width / 2,
        height / 2,
    )

    canvas.rotate(35)

    canvas.drawCentredString(
        0,
        0,
        "Laura Daniela Hernandez Ramos",
    )

    canvas.restoreState()

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    canvas.saveState()

    canvas.setFont(
        "Helvetica",
        8,
    )

    canvas.setFillColor(
        colors.grey
    )

    canvas.drawString(
        1.2 * cm,
        0.7 * cm,
        "Network Anomaly Detector",
    )

    canvas.drawRightString(
        width - 1.2 * cm,
        0.7 * cm,
        f"Page {document.page}",
    )

    canvas.restoreState()


# ============================================================
# CREATE PDF
# ============================================================

def create_pdf_report(df):

    buffer = BytesIO()

    page_size = landscape(A4)

    document = SimpleDocTemplate(
        buffer,
        pagesize=page_size,
        rightMargin=1.2 * cm,
        leftMargin=1.2 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        alignment=TA_CENTER,
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=16,
    )

    heading_style = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        spaceBefore=10,
        spaceAfter=8,
    )

    normal_style = ParagraphStyle(
        "NormalReport",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
    )

    story = []

    # ========================================================
    # TITLE
    # ========================================================

    story.append(
        Paragraph(
            "Network Anomaly Detector",
            title_style,
        )
    )

    story.append(
        Paragraph(
            "Real-Time Network Monitoring and "
            "Anomaly Analysis",
            subtitle_style,
        )
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    report_date = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    total = len(df)

    if "prediction" in df.columns:

        prediction_numeric = pd.to_numeric(
            df["prediction"],
            errors="coerce",
        ).fillna(0)

        anomalies = int(
            (
                prediction_numeric == 1
            ).sum()
        )

    else:

        anomalies = 0

    anomaly_pct = (
        anomalies / total * 100
        if total > 0
        else 0
    )

    latest = df.iloc[-1]

    severity = str(
        latest.get(
            "severity",
            "N/A",
        )
    )

    score = latest.get(
        "anomaly_score",
        "N/A",
    )

    reason = friendly_reason(
        latest.get(
            "reason",
            "N/A",
        )
    )

    interface = str(
        latest.get(
            "active_interface",
            NETWORK_INTERFACE,
        )
    )

    info_data = [

        [
            "Report date",
            report_date,
            "Total records",
            str(total),
        ],

        [
            "Anomalies",
            str(anomalies),
            "Anomaly rate",
            f"{anomaly_pct:.2f}%",
        ],

        [
            "Current severity",
            severity,
            "Current score",
            str(score),
        ],

        [
            "Current status",
            reason,
            "Interface",
            interface,
        ],
    ]

    info_table = Table(
        info_data,
        colWidths=[
            3.2 * cm,
            5.0 * cm,
            3.2 * cm,
            5.0 * cm,
        ],
    )

    info_table.setStyle(
        TableStyle(
            [

                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    colors.HexColor("#EDEDED"),
                ),

                (
                    "BACKGROUND",
                    (2, 0),
                    (2, -1),
                    colors.HexColor("#EDEDED"),
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.grey,
                ),

                (
                    "FONTNAME",
                    (0, 0),
                    (0, -1),
                    "Helvetica-Bold",
                ),

                (
                    "FONTNAME",
                    (2, 0),
                    (2, -1),
                    "Helvetica-Bold",
                ),

                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    8,
                ),

                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),

                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),

                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
            ]
        )
    )

    story.append(info_table)

    story.append(
        Spacer(
            1,
            0.4 * cm,
        )
    )

    # ========================================================
    # NETWORK SUMMARY
    # ========================================================

    story.append(
        Paragraph(
            "Network Summary",
            heading_style,
        )
    )

    summary_columns = [

        "latency_ms",

        "packet_loss_pct",

        "throughput_tx_mbps",

        "throughput_rx_mbps",
    ]

    metric_names = {

        "latency_ms":
            "Latency (ms)",

        "packet_loss_pct":
            "Packet Loss (%)",

        "throughput_tx_mbps":
            "TX Throughput (Mbps)",

        "throughput_rx_mbps":
            "RX Throughput (Mbps)",
    }

    summary_data = [

        [
            "Metric",
            "Minimum",
            "Average",
            "Maximum",
        ]
    ]

    for column in summary_columns:

        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            continue

        summary_data.append(
            [

                metric_names.get(
                    column,
                    column,
                ),

                f"{values.min():.3f}",

                f"{values.mean():.3f}",

                f"{values.max():.3f}",
            ]
        )

    if len(summary_data) > 1:

        summary_table = Table(
            summary_data,
            colWidths=[
                6 * cm,
                4 * cm,
                4 * cm,
                4 * cm,
            ],
        )

        summary_table.setStyle(
            TableStyle(
                [

                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#D9D9D9"),
                    ),

                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.4,
                        colors.grey,
                    ),

                    (
                        "FONTNAME",
                        (0, 0),
                        (-1, 0),
                        "Helvetica-Bold",
                    ),

                    (
                        "FONTSIZE",
                        (0, 0),
                        (-1, -1),
                        8,
                    ),

                    (
                        "ALIGN",
                        (1, 1),
                        (-1, -1),
                        "RIGHT",
                    ),
                ]
            )
        )

        story.append(summary_table)

    # ========================================================
    # ANOMALY EVENTS
    # ========================================================

    story.append(
        Paragraph(
            "Anomaly Events",
            heading_style,
        )
    )

    if "prediction" in df.columns:

        anomaly_df = df[
            df["prediction"] == 1
        ].copy()

    else:

        anomaly_df = pd.DataFrame()

    if anomaly_df.empty:

        story.append(
            Paragraph(
                "No anomaly events were detected.",
                normal_style,
            )
        )

    else:

        columns = [

            "timestamp",

            "active_interface",

            "prediction",

            "anomaly_score",

            "severity",

            "reason",
        ]

        available = [

            column

            for column in columns

            if column in anomaly_df.columns
        ]

        display_df = anomaly_df.tail(20)

        table_data = []

        header_map = {

            "timestamp":
                "Timestamp",

            "active_interface":
                "Interface",

            "prediction":
                "Prediction",

            "anomaly_score":
                "Anomaly Score",

            "severity":
                "Severity",

            "reason":
                "Reason",
        }

        table_data.append(
            [
                header_map.get(
                    column,
                    column,
                )

                for column in available
            ]
        )

        for _, row in display_df.iterrows():

            values = []

            for column in available:

                value = row[column]

                if pd.isna(value):

                    value = ""

                elif column == "anomaly_score":

                    try:

                        value = (
                            f"{float(value):.5f}"
                        )

                    except Exception:

                        value = str(value)

                elif column == "reason":

                    value = friendly_reason(
                        value
                    )

                else:

                    value = str(value)

                values.append(value)

            table_data.append(values)

        table = Table(
            table_data,
            repeatRows=1,
        )

        table.setStyle(
            TableStyle(
                [

                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#D9D9D9"),
                    ),

                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.black,
                    ),

                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.3,
                        colors.grey,
                    ),

                    (
                        "FONTNAME",
                        (0, 0),
                        (-1, 0),
                        "Helvetica-Bold",
                    ),

                    (
                        "FONTSIZE",
                        (0, 0),
                        (-1, -1),
                        6.5,
                    ),

                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "MIDDLE",
                    ),
                ]
            )
        )

        story.append(table)

    # ========================================================
    # BUILD PDF
    # ========================================================

    document.build(
        story,
        onFirstPage=add_pdf_watermark,
        onLaterPages=add_pdf_watermark,
    )

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# DASHBOARD
# ============================================================

def render_dashboard(selected_mode):

    df = load_data_for_mode(
        selected_mode
    )

    if df is None:
        return

    if df.empty:

        st.info(
            "No data available yet."
        )

        return

    df = prepare_dataframe(df)

    if df is None or df.empty:
        return

    # ========================================================
    # BASIC METRICS
    # ========================================================

    total = len(df)

    if "prediction" in df.columns:

        predictions = pd.to_numeric(
            df["prediction"],
            errors="coerce",
        ).fillna(0)

        n_anom = int(
            (
                predictions == 1
            ).sum()
        )

    else:

        n_anom = 0

    pct_anom = (

        n_anom / total * 100

        if total > 0

        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total records",
        total,
    )

    col2.metric(
        "Anomalies detected",
        n_anom,
    )

    col3.metric(
        "Anomaly %",
        f"{pct_anom:.2f}%",
    )

    col4.metric(
        "Monitor",
        (
            "RUNNING"
            if monitor_is_running()
            else "STOPPED"
        ),
    )

    # ========================================================
    # CURRENT STATUS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "Current status"
    )

    latest = df.iloc[-1]

    if "timestamp" in df.columns:

        timestamp = latest["timestamp"]

        st.caption(
            f"Last update: {timestamp}"
        )

    col1, col2, col3, col4 = st.columns(4)

    # --------------------------------------------------------
    # Severity
    # --------------------------------------------------------

    severity = str(
        latest.get(
            "severity",
            "N/A",
        )
    )

    col1.metric(
        "Severity",
        severity,
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = latest.get(
        "prediction",
        "N/A",
    )

    col2.metric(
        "Prediction",
        str(prediction),
    )

    # --------------------------------------------------------
    # Score
    # --------------------------------------------------------

    score = latest.get(
        "anomaly_score",
        None,
    )

    if pd.notna(score):

        score_text = (
            f"{float(score):.5f}"
        )

    else:

        score_text = "N/A"

    col3.metric(
        "Anomaly score",
        score_text,
    )

    # --------------------------------------------------------
    # Friendly status
    # --------------------------------------------------------

    reason = friendly_reason(
        latest.get(
            "reason",
            "N/A",
        )
    )

    col4.metric(
        "Status",
        reason,
    )

    # ========================================================
    # NETWORK INFORMATION
    # ========================================================

    st.markdown("---")

    st.subheader(
        "Network information"
    )

    col1, col2, col3, col4 = st.columns(4)

    # --------------------------------------------------------
    # Interface
    # --------------------------------------------------------

    interface = str(
        latest.get(
            "active_interface",
            NETWORK_INTERFACE,
        )
    )

    col1.metric(
        "Interface",
        interface,
    )

    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    if (
        "latency_ms" in latest
        and pd.notna(
            latest["latency_ms"]
        )
    ):

        latency = (
            f"{float(latest['latency_ms']):.2f} ms"
        )

    else:

        latency = "N/A"

    col2.metric(
        "Latency",
        latency,
    )

    # --------------------------------------------------------
    # Packet loss
    # --------------------------------------------------------

    if (
        "packet_loss_pct" in latest
        and pd.notna(
            latest["packet_loss_pct"]
        )
    ):

        packet_loss = (
            f"{float(latest['packet_loss_pct']):.2f}%"
        )

    else:

        packet_loss = "N/A"

    col3.metric(
        "Packet loss",
        packet_loss,
    )

    # --------------------------------------------------------
    # TX
    # --------------------------------------------------------

    if (
        "throughput_tx_mbps" in latest
        and pd.notna(
            latest["throughput_tx_mbps"]
        )
    ):

        tx = (
            f"{float(latest['throughput_tx_mbps']):.3f} Mbps"
        )

    else:

        tx = "N/A"

    col4.metric(
        "TX throughput",
        tx,
    )

    # --------------------------------------------------------
    # RX
    # --------------------------------------------------------

    if (
        "throughput_rx_mbps" in latest
        and pd.notna(
            latest["throughput_rx_mbps"]
        )
    ):

        rx = (
            f"{float(latest['throughput_rx_mbps']):.3f} Mbps"
        )

    else:

        rx = "N/A"

    st.caption(
        f"RX throughput: {rx}"
    )

    # ========================================================
    # TIME SERIES
    # ========================================================

    st.markdown("---")

    st.subheader(
        "Real-time network metrics"
    )

    features_to_plot = [

        (
            "latency_ms",
            "Latency",
            "ms",
        ),

        (
            "packet_loss_pct",
            "Packet Loss",
            "%",
        ),

        (
            "throughput_tx_mbps",
            "TX Throughput",
            "Mbps",
        ),

        (
            "throughput_rx_mbps",
            "RX Throughput",
            "Mbps",
        ),
    ]

    for feature, title, unit in features_to_plot:

        if feature not in df.columns:
            continue

        if "timestamp" not in df.columns:
            continue

        plot_df = df[
            [
                "timestamp",
                feature,
            ]
        ].copy()

        plot_df[feature] = pd.to_numeric(
            plot_df[feature],
            errors="coerce",
        )

        plot_df = plot_df.dropna(
            subset=[feature]
        )

        if plot_df.empty:
            continue

        fig, ax = plt.subplots(
            figsize=(10, 2.5)
        )

        ax.plot(
            plot_df["timestamp"],
            plot_df[feature],
            linewidth=1.5,
        )

        # ----------------------------------------------------
        # Highlight anomalies
        # ----------------------------------------------------

        if "prediction" in df.columns:

            anomaly_df = df[
                df["prediction"] == 1
            ].copy()

            if not anomaly_df.empty:

                anomaly_df[feature] = pd.to_numeric(
                    anomaly_df[feature],
                    errors="coerce",
                )

                anomaly_df = anomaly_df.dropna(
                    subset=[feature]
                )

                if not anomaly_df.empty:

                    ax.scatter(
                        anomaly_df["timestamp"],
                        anomaly_df[feature],
                        s=22,
                        label="Anomaly",
                    )

                    ax.legend()

        ax.set_title(
            title,
            fontsize=10,
        )

        ax.set_xlabel(
            "Time",
            fontsize=8,
        )

        ax.set_ylabel(
            unit,
            fontsize=8,
        )

        ax.tick_params(
            axis="both",
            labelsize=7,
        )

        ax.grid(
            alpha=0.25
        )

        fig.autofmt_xdate()

        fig.tight_layout()

        st.pyplot(
            fig,
            clear_figure=True,
        )

    # ========================================================
    # ANOMALY EVENTS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "Anomaly events"
    )

    if "prediction" not in df.columns:

        st.info(
            "No anomaly prediction data available."
        )

    else:

        anomalies = df[
            df["prediction"] == 1
        ].copy()

        if anomalies.empty:

            st.success(
                "No anomalies detected."
            )

        else:

            if "anomaly_score" in anomalies.columns:

                anomalies = anomalies.sort_values(
                    "anomaly_score",
                    ascending=False,
                )

            # ------------------------------------------------
            # Only user-friendly columns
            # ------------------------------------------------

            display_columns = [

                "timestamp",

                "active_interface",

                "severity",

                "reason",

                "latency_ms",

                "packet_loss_pct",

                "anomaly_score",
            ]

            available_columns = [

                column

                for column in display_columns

                if column in anomalies.columns
            ]

            display_anomalies = anomalies[
                available_columns
            ].copy()

            rename_map = {

                "timestamp":
                    "Timestamp",

                "active_interface":
                    "Interface",

                "severity":
                    "Severity",

                "reason":
                    "Status",

                "latency_ms":
                    "Latency (ms)",

                "packet_loss_pct":
                    "Packet Loss (%)",

                "anomaly_score":
                    "Anomaly Score",
            }

            display_anomalies = (
                display_anomalies.rename(
                    columns=rename_map
                )
            )

            if "Status" in display_anomalies.columns:

                display_anomalies["Status"] = (
                    display_anomalies[
                        "Status"
                    ].apply(
                        friendly_reason
                    )
                )

            st.dataframe(
                display_anomalies.head(
                    MAX_ANOMALY_ROWS
                ),
                use_container_width=True,
                hide_index=True,
            )

    # ========================================================
    # FEATURE DISTRIBUTIONS
    # ========================================================

    with st.expander(
        "Feature distributions"
    ):

        for feature in FEATURE_COLS:

            if feature not in df.columns:
                continue

            values = pd.to_numeric(
                df[feature],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            fig, ax = plt.subplots(
                figsize=(7, 2.5)
            )

            ax.hist(
                values,
                bins=40,
            )

            ax.set_title(
                feature,
                fontsize=10,
            )

            ax.set_xlabel(
                feature,
                fontsize=8,
            )

            ax.set_ylabel(
                "Frequency",
                fontsize=8,
            )

            ax.tick_params(
                axis="both",
                labelsize=7,
            )

            fig.tight_layout()

            st.pyplot(
                fig,
                clear_figure=True,
            )

    # ========================================================
    # PDF REPORT
    # ========================================================

    st.markdown("---")

    st.subheader(
        "Network report"
    )

    st.write(
        "Download a PDF report containing the current "
        "network monitoring and anomaly analysis."
    )

    try:

        pdf_data = create_pdf_report(
            df
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        filename = (
            "network_anomaly_report_"
            f"{timestamp}.pdf"
        )

        # ----------------------------------------------------
        # DIRECT DOWNLOAD
        # ----------------------------------------------------

        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_data,
            file_name=filename,
            mime="application/pdf",
            use_container_width=True,
        )

    except Exception as exc:

        st.error(
            "Could not generate the PDF report."
        )

        st.exception(exc)

    # ========================================================
    # REFRESH MESSAGE
    # ========================================================

    if auto_refresh:

        st.caption(
            f"Automatic refresh every "
            f"{REFRESH_SECONDS} seconds."
        )


# ============================================================
# RENDER DASHBOARD
# ============================================================

if auto_refresh:

    @st.fragment(
        run_every=REFRESH_SECONDS
    )
    def dashboard_fragment():

        render_dashboard(
            mode
        )

    dashboard_fragment()

else:

    render_dashboard(
        mode
    )