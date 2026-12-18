"""Structured live event log component for Campus Vision AI."""

import pandas as pd
import streamlit as st


def render_event_log_panel(snap: dict, max_rows: int = 100) -> None:
    """Render real in-memory session events with filtering and empty state."""
    events = snap["events"]
    st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
    st.markdown('<div class="cv-panel-title">Live Event Log</div>', unsafe_allow_html=True)

    if not events:
        st.info(
            "No events logged yet. Entry/exit crossings, quality flags, and lighting alerts "
            "appear here in real time as video frames are processed."
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    event_types = sorted({e.event_type for e in events})
    selected = st.multiselect(
        "Filter by Event Type",
        options=event_types,
        default=event_types,
        key="event_log_filter",
    )

    filtered = [e for e in events if e.event_type in selected][:max_rows]
    if not filtered:
        st.info("No events match the selected filter.")
    else:
        df = pd.DataFrame(
            [
                {
                    "Timestamp": e.time_str,
                    "Tracking ID": e.track_id,
                    "Event Type": e.event_type,
                    "Description": e.description,
                    "Status": e.status,
                }
                for e in filtered
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)

