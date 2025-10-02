import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# -----------------------------
# إعداد الصفحة
# -----------------------------
st.set_page_config(
    page_title="Brain Tumor Segmentation",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧠 Brain MRI Tumor Segmentation")
st.write("⬆️ ارفع صورة MRI وسيقوم النموذج بالتنبؤ بمناطق الورم تلقائياً.")

# -----------------------------
# الدوال المساعدة
# -----------------------------
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice

def iou_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

@st.cache_resource
def load_segmentation_model():
    model = load_model(
        "seg_model.h5",
        custom_objects={
            "dice_coef": dice_coef,
            "dice_loss": dice_loss,
            "bce_dice_loss": bce_dice_loss,
            "iou_metric": iou_metric
        }
    )
    return model

model = load_segmentation_model()

# -----------------------------
# معالجة الصورة
# -----------------------------
def preprocess_image(img, target_size=(128,128)):
    img = cv2.resize(img, target_size)
    if len(img.shape) == 2:  # لو رمادي نحوله لـ 3 قنوات
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # (1,H,W,3)
    return img

def predict_mask(img, threshold=0.3):
    pred = model.predict(img, verbose=0)
    pred_mask = (pred[0,:,:,0] > threshold).astype(np.uint8)
    return pred_mask

# -----------------------------
# واجهة المستخدم
# -----------------------------
uploaded_file = st.file_uploader("📤 ارفع صورة MRI", type=["jpg", "jpeg", "png", "tif", "tiff"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    # 👇 أولاً: عرض الصورة الأصلية فقط
    st.subheader("📌 الصورة الأصلية")
    st.image(image_array, caption="Original MRI")

    # 👇 بعد كده نعرض الـ Threshold slider
    threshold = st.slider("⚙️ Threshold لاستخراج الورم", 0.0, 1.0, 0.3, 0.01)

    # التنبؤ
    X = preprocess_image(image_array)
    pred_mask = predict_mask(X, threshold)

    # Resize mask to original
    pred_mask_resized = cv2.resize(pred_mask, (image_array.shape[1], image_array.shape[0]))

    # Overlay
    overlay = image_array.copy()
    overlay[pred_mask_resized == 1] = [255,0,0]  # الأحمر = ورم

    # -----------------------------
    # Classification
    # -----------------------------
    tumor_pixels = np.sum(pred_mask_resized)
    if tumor_pixels > 50:  # لو فيه بكسلات كفاية
        classification = "🟥 Tumor Detected"
    else:
        classification = "🟩 No Tumor"

    st.subheader("📌 Classification Result")
    st.write(classification)
    st.write("Tumor Pixels:", tumor_pixels)

    # -----------------------------
    # عرض النتائج
    # -----------------------------
    st.subheader("🩻 النتائج")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(image_array, caption="Original MRI")

    with col2:
        st.image(pred_mask_resized*255, caption="Predicted Mask", clamp=True)

    with col3:
        st.image(overlay, caption="Overlay")

else:
    st.info("⬆️ من فضلك ارفع صورة MRI للمتابعة")
