import streamlit as st
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from pathlib import Path

MODEL_ID = "LourivalGontijo/plantvillage-mobilenetv2"
CONFIDENCE_THRESHOLD = 0.50

st.set_page_config(
    page_title="سامانه هوشمند تشخیص بیماری گیاهان",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- ظاهر برنامه ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Vazirmatn', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 10% 5%, rgba(99,102,241,.20), transparent 28%),
      radial-gradient(circle at 90% 15%, rgba(34,197,94,.12), transparent 25%),
      linear-gradient(135deg, #07111f 0%, #10172b 55%, #15112b 100%);
    color: #f8fafc;
}
[data-testid="stHeader"] { background: rgba(0,0,0,0); }
.block-container { padding-top: 2rem; max-width: 1250px; }
.hero {
    padding: 28px 30px; border: 1px solid rgba(148,163,184,.22);
    border-radius: 24px; background: linear-gradient(120deg, rgba(30,41,59,.92), rgba(49,46,129,.52));
    box-shadow: 0 18px 55px rgba(0,0,0,.22); margin-bottom: 22px;
}
.hero h1 { color: #fff; font-size: 2rem; margin: 0 0 8px 0; font-weight: 800; }
.hero p { color: #cbd5e1; margin: 0; font-size: 1rem; }
.panel {
    padding: 20px; border: 1px solid rgba(148,163,184,.20);
    border-radius: 20px; background: rgba(15,23,42,.72);
    box-shadow: 0 12px 35px rgba(0,0,0,.18); margin-bottom: 16px;
}
.metric {
    padding: 16px; border-radius: 16px; background: rgba(30,41,59,.85);
    border: 1px solid rgba(129,140,248,.25); text-align: center;
}
.metric .value { font-size: 1.45rem; font-weight: 800; color: #a5b4fc; }
.metric .label { color: #cbd5e1; font-size: .88rem; }
.result-good { border-right: 5px solid #22c55e; }
.result-warn { border-right: 5px solid #f59e0b; }
.small-muted { color: #94a3b8; font-size: .88rem; }
div.stButton > button {
    border: 0; border-radius: 12px; padding: .65rem 1rem;
    background: linear-gradient(90deg,#6366f1,#8b5cf6); color: white;
    font-weight: 700; width: 100%;
}
div.stButton > button:hover { color: white; border: 1px solid #c4b5fd; }
[data-testid="stFileUploader"] {
    border: 1px dashed rgba(165,180,252,.55); border-radius: 16px;
    background: rgba(30,41,59,.38); padding: 10px;
}
section[data-testid="stSidebar"] {
    background: rgba(8,15,30,.96); border-left: 1px solid rgba(148,163,184,.15);
}
</style>
""", unsafe_allow_html=True)

# ---------- نام‌گذاری فارسی کلاس‌ها ----------
def translate_label(label: str):
    label = label.replace("___", " — ").replace("_", " ").replace(",", "")
    replacements = {
        "Apple": "سیب", "Blueberry": "بلوبری", "Cherry (including sour)": "گیلاس",
        "Corn (maize)": "ذرت", "Grape": "انگور", "Orange": "پرتقال",
        "Peach": "هلو", "Pepper bell": "فلفل دلمه‌ای", "Potato": "سیب‌زمینی",
        "Raspberry": "تمشک", "Soybean": "سویا", "Squash": "کدو",
        "Strawberry": "توت‌فرنگی", "Tomato": "گوجه‌فرنگی",
        "healthy": "سالم", "Early blight": "لکه‌برگی زودرس",
        "Late blight": "بیماری بادزدگی دیررس", "Bacterial spot": "لکه باکتریایی",
        "Black rot": "پوسیدگی سیاه", "Esca (Black Measles)": "بیماری اسکای انگور",
        "Leaf blight (Isariopsis Leaf Spot)": "سوختگی برگ",
        "Leaf Mold": "کپک برگ", "Septoria leaf spot": "لکه‌برگی سپتوریا",
        "Spider mites Two-spotted spider mite": "آلودگی کنه تارعنکبوتی",
        "Target Spot": "لکه هدفی", "Tomato Yellow Leaf Curl Virus": "ویروس پیچیدگی برگ زرد",
        "Tomato mosaic virus": "ویروس موزاییک گوجه‌فرنگی",
        "Powdery mildew": "سفیدک پودری", "Leaf scorch": "سوختگی برگ",
        "Cedar apple rust": "زنگ سرو-سیب", "Apple scab": "لکه سیاه سیب",
        "Cercospora leaf spot Gray leaf spot": "لکه‌برگی سرکوسپورایی",
        "Common rust": "زنگ معمولی", "Northern Leaf Blight": "سوختگی برگ شمالی",
        "Huanglongbing": "بیماری سبزشدن مرکبات",
        "Haunglongbing (Citrus greening)": "بیماری سبزشدن مرکبات",
    }
    # مرتب‌سازی کلیدهای طولانی‌تر برای جلوگیری از جایگزینی ناقص
    for old in sorted(replacements, key=len, reverse=True):
        label = label.replace(old, replacements[old])
    return label.replace("  ", " ").strip()

@st.cache_resource(show_spinner=False)
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model

# ---------- نوار کناری ----------
with st.sidebar:
    st.markdown("## 🌿 راهنمای سامانه")
    st.markdown("**گیاهان مورد پشتیبانی در مدل:**")
    st.markdown("- گوجه‌فرنگی\n- سیب‌زمینی\n- فلفل دلمه‌ای\n- انگور\n- سیب، ذرت، هلو و چند گیاه دیگر")
    st.divider()
    st.markdown("### نکته برای عکس بهتر")
    st.markdown("- فقط یک برگ در تصویر باشد.\n- برگ واضح و در نور مناسب باشد.\n- از فاصله خیلی دور عکس نگیرید.\n- تا حد امکان پس‌زمینه ساده باشد.")
    st.caption("نسخه آموزشی؛ نتیجه جایگزین نظر کارشناس گیاه‌پزشکی نیست.")

# ---------- سربرگ ----------
st.markdown("""
<div class="hero" dir="rtl">
  <h1>🌿 سامانه هوشمند تشخیص بیماری گیاهان</h1>
  <p>تحلیل تصویر برگ با استفاده از یادگیری عمیق و مدل طبقه‌بندی تصویر</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.05, 1], gap="large")
with left:
    st.markdown('<div class="panel" dir="rtl"><h3>📤 بارگذاری تصویر برگ</h3><p class="small-muted">یک تصویر واضح از برگ گیاه انتخاب کنید.</p></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("انتخاب تصویر", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="تصویر انتخاب‌شده", use_container_width=True)
    else:
        st.markdown("""
        <div class="panel" dir="rtl" style="text-align:center;padding:55px 15px">
          <div style="font-size:3.2rem">🍃</div>
          <h4>هنوز تصویری انتخاب نشده است</h4>
          <p class="small-muted">پس از انتخاب عکس، دکمه تحلیل را بزنید.</p>
        </div>
        """, unsafe_allow_html=True)
    analyze = st.button("🔍 تحلیل تصویر و تشخیص بیماری", disabled=uploaded_file is None)

with right:
    st.markdown('<div class="panel" dir="rtl"><h3>🧠 نتیجه تحلیل هوشمند</h3><p class="small-muted">نتیجه پس از پردازش تصویر در این قسمت نمایش داده می‌شود.</p></div>', unsafe_allow_html=True)
    if analyze and uploaded_file:
        try:
            with st.spinner("در حال بارگذاری مدل و بررسی تصویر... در اولین اجرا دانلود مدل ممکن است چند دقیقه طول بکشد."):
                processor, model = load_model()
                inputs = processor(images=image, return_tensors="pt")
                with torch.no_grad():
                    logits = model(**inputs).logits
                    probabilities = torch.softmax(logits, dim=-1)[0]
                values, indices = torch.topk(probabilities, k=3)
                id2label = model.config.id2label
                best_score = float(values[0])
                best_label = id2label[int(indices[0])]
                best_fa = translate_label(best_label)
                is_healthy = "healthy" in best_label.lower()

            if best_score < CONFIDENCE_THRESHOLD:
                st.markdown(f"""
                <div class="panel result-warn" dir="rtl">
                  <h3>⚠️ نتیجه قطعی نیست</h3>
                  <p>مدل با اطمینان کافی نتوانسته وضعیت برگ را مشخص کند.</p>
                  <p><b>نزدیک‌ترین دسته:</b> {best_fa}</p>
                </div>
                """, unsafe_allow_html=True)
                st.info("لطفاً از یک برگ، در نور مناسب و با وضوح بیشتر عکس بگیرید. اگر گیاه یا بیماری خارج از دسته‌های آموزش مدل باشد، نتیجه قابل اتکا نیست.")
            else:
                status = "برگ سالم به نظر می‌رسد" if is_healthy else "نشانه‌های بیماری شناسایی شده است"
                style = "result-good" if is_healthy else "result-warn"
                st.markdown(f"""
                <div class="panel {style}" dir="rtl">
                  <h3>{'✅' if is_healthy else '⚠️'} {status}</h3>
                  <p><b>گیاه و وضعیت شناسایی‌شده:</b></p>
                  <h2 style="color:#c4b5fd">{best_fa}</h2>
                </div>
                """, unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f'<div class="metric"><div class="value">{best_score*100:.1f}%</div><div class="label">امتیاز اطمینان مدل</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric"><div class="value">{len(model.config.id2label)}</div><div class="label">تعداد دسته‌های مدل</div></div>', unsafe_allow_html=True)

            st.markdown("#### سه پیش‌بینی برتر")
            for score, idx in zip(values.tolist(), indices.tolist()):
                label = translate_label(id2label[int(idx)])
                st.write(f"**{label}** — {score*100:.1f}%")
                st.progress(float(score))

            st.caption("امتیاز اطمینان، احتمال خروجی مدل است و به معنی تضمین صحت تشخیص نیست.")
        except Exception as e:
            st.error("در اجرای مدل خطایی رخ داد.")
            st.code(str(e))
            st.info("اتصال اینترنت را بررسی کنید. اگر خطا ادامه داشت، تصویر خطا را برای پشتیبانی ارسال کنید.")
    else:
        st.markdown("""
        <div class="panel" dir="rtl" style="min-height:250px;text-align:center;padding-top:65px">
          <div style="font-size:3rem">🔬</div>
          <h4>آماده بررسی تصویر</h4>
          <p class="small-muted">ابتدا تصویر برگ را بارگذاری و سپس دکمه تحلیل را انتخاب کنید.</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div dir="rtl" style="text-align:center;color:#94a3b8;font-size:.85rem">
پروژه آموزشی پایتون | تشخیص بیماری گیاهان با هوش مصنوعی<br>
این سامانه ابزار کمکی آموزشی است؛ برای تصمیم درمانی، نظر کارشناس کشاورزی لازم است.
</div>
""", unsafe_allow_html=True)
