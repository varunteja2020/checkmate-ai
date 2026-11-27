import time, json, glob, os
import streamlit as st
from src.vision import analyze_checkout_clip
from src.rules import reconcile_transaction

st.set_page_config(page_title="CheckMate AI", layout="wide")
st.title("CheckMate — Self-Checkout AI Verification")

if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

clip_files = sorted(glob.glob("data/clips/*.mp4"))
if not clip_files:
    st.warning("Upload .mp4 videos into MyDrive/CheckMate/data/clips/ first.")
    st.stop()

selected_clip = st.sidebar.selectbox("Choose Checkout Scenario", clip_files)
base_name = os.path.splitext(os.path.basename(selected_clip))[0]
with open(f"data/pos/{base_name}.json") as f:
    pos_data = json.load(f)

tab1, tab2 = st.tabs(["🛒 Shopper Kiosk", "🛡️ Attendant Dashboard"])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.video(selected_clip)
        run_btn = st.button("Verify Bagging Event", type="primary")
    with c2:
        st.subheader(f"Receipt — {pos_data['lane_id']}")
        for item in pos_data["items"]:
            st.write(f"**{item['qty']}x {item['name']}** — ${item['unit_price']:.2f}")

        if run_btn:
            t0 = time.time()
            with st.spinner("Analyzing video + receipt..."):
                vis, img = analyze_checkout_clip(selected_clip)
                verdict = reconcile_transaction(vis, pos_data)
            latency = round(time.time() - t0, 2)

            st.metric("Decision Latency", f"{latency}s", delta="Target <= 2.5s")
            if verdict["status"] == "VERIFIED_MATCH":
                st.success(verdict["shopper_nudge"])
            else:
                st.warning(verdict["shopper_nudge"])
                st.session_state.audit_log.append({
                    "Basket": pos_data["basket_id"],
                    "Rule": verdict["rule_triggered"],
                    "Alert": verdict["attendant_alert"],
                    "Exposure": f"${verdict['exposure_usd']:.2f}",
                    "Latency": f"{latency}s"
                })
            st.image(img, caption="YOLOv8 + Grounded Frame", use_container_width=True)
            st.json({"vision": vis, "verdict": verdict})

with tab2:
    st.subheader("Live Loss-Prevention Alert Queue")
    if st.session_state.audit_log:
        st.table(st.session_state.audit_log)
    else:
        st.info("No mismatches flagged yet.")
