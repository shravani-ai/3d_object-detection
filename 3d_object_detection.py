
import streamlit as st
import cv2
import urllib
import numpy as np
import mediapipe as mp
import tempfile
import time

mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils


st.set_page_config(
    page_title="3D Object Detection (MediaPipe)",
    page_icon="🧊",
    layout="wide"
)

st.markdown("""
<style>
    body { background-color: #0d1117; }
    .main { background-color: #0d1117; }
    h1, h2, h3 { color: #4ba3ff; }
    .stButton button {
        background: linear-gradient(90deg, #007bff, #6610f2);
        color: white;
        border-radius: 10px;
        padding: 10px 30px;
    }
    .stButton button:hover {
        background: linear-gradient(90deg, #0056b3, #520dc2);
        color: white;
    }
</style>
""", unsafe_allow_html=True)


st.title("🧊 MediaPipe 3D Object Detection")
st.write("### Detect 3D bounding boxes and axes on objects using MediaPipe Objectron")

tabs = st.tabs(["📷 Image URL Detection", "🎥 Video File Detection"])


with tabs[0]:
    st.header("📷 3D Object Detection From Image URL")

    url = st.text_input("Enter Image URL")

    if st.button("🔍 Detect Object"):
        if url.strip() == "":
            st.warning("Please enter a valid image URL.")
        else:
            try:
                # Read image from URL
                req = urllib.request.urlopen(url)
                arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                st.image(img, caption="Input Image", use_column_width=True, width=30)

                # Objectron model
                objectron = mp_objectron.Objectron(
                    static_image_mode=True,
                    max_num_objects=5,
                    min_detection_confidence=0.3,
                    model_name='Cup'
                )

                results = objectron.process(img)

                if not results.detected_objects:
                    st.error("No objects detected.")
                else:
                    annotated = img.copy()
                    for obj in results.detected_objects:
                        mp_drawing.draw_landmarks(
                            annotated,
                            obj.landmarks_2d,
                            mp_objectron.BOX_CONNECTIONS
                        )
                        mp_drawing.draw_axis(
                            annotated,
                            obj.rotation,
                            obj.translation
                        )

                    st.image(annotated, caption="3D Detection Output", use_column_width=True)

            except:
                st.error("⚠ Unable to load the image. Please check the URL.")


with tabs[1]:
    st.header("🎥 3D Object Detection From Video")

    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

    start_btn = st.button("▶ Start Detection")
    stop_btn = st.button("⛔ Stop Detection")

    if start_btn:
        if uploaded_video is None:
            st.warning("Please upload a video file first.")
        else:
            # Save temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())

            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()
            fps_display = st.empty()

            objectron = mp_objectron.Objectron(
                static_image_mode=False,
                max_num_objects=5,
                min_detection_confidence=0.4,
                min_tracking_confidence=0.70,
                model_name='Cup'
            )

            prev_time = time.time()

            while cap.isOpened():
                if stop_btn:
                    break

                success, frame = cap.read()
                if not success:
                    break

                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = objectron.process(img_rgb)

                if results.detected_objects:
                    for obj in results.detected_objects:
                        mp_drawing.draw_landmarks(
                            img_rgb,
                            obj.landmarks_2d,
                            mp_objectron.BOX_CONNECTIONS
                        )
                        mp_drawing.draw_axis(
                            img_rgb,
                            obj.rotation,
                            obj.translation
                        )

                # FPS Calculation
                curr_time = time.time()
                fps = 1 / (curr_time - prev_time)
                prev_time = curr_time

                fps_display.markdown(f"### 🔵 FPS: {fps:.2f}")

                stframe.image(img_rgb, channels="RGB", use_column_width=True)

            cap.release()
