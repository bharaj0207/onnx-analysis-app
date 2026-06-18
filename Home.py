import streamlit as st

st.set_page_config(
    page_title="Quant Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🔬 Quant Lab")
st.markdown("Welcome to the unified toolkit for comprehensively characterizing, comparing, and quantizing ONNX neural networks. Select a tool module below to begin.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.header("🔍 ONNX Parameter Analysis")
    st.markdown("Deep dive into the statistical distributions of an ONNX model or compare drifts between two ONNX models.")
    if st.button("Launch Analysis", use_container_width=True, type="secondary"):
        st.switch_page("pages/1_🔍_ONNX_Parameter_Analysis.py")

with col2:
    st.header("🔬 Quant Lab")
    st.markdown("Run dynamic range analysis, review agentic 8-bit/16-bit recommendations, inspect sensitivity queues, and execute AIMET QDQ validation.")
    if st.button("Launch Quant Lab", use_container_width=True, type="primary"):
        st.switch_page("pages/2_🔬_Quant_Lab.py")
        
st.divider()
st.info("Tip: Always ensure your input data matches the model's required dimensionality and dtype.")
