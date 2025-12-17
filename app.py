import streamlit as st
from ai_model import create_and_train_model

# Page config
st.set_page_config(
    page_title="Arabic Command AI",
    page_icon="🤖",
    layout="wide"
)

# Load model
@st.cache_data
def load_model():
    """Load and train model (cached by Streamlit)"""
    return create_and_train_model()

# Title
st.title("🤖 نظام تصنيف الأوامر العربية باستخدام تعلم الآلة")
st.markdown("---")

# ========== شرح المشروع ==========
with st.expander("📚 ما هو هذا المشروع؟", expanded=True):
    st.markdown("""
    ### 🎯 الهدف من المشروع
    
    هذا التطبيق هو **نظام ذكي لتصنيف النصوص العربية** يستخدم تقنيات **تعلم الآلة (Machine Learning)** 
    للتعرف على نوع الأمر الذي يكتبه المستخدم باللغة العربية وتحديد الدالة (Function) المناسبة لتنفيذه.
    
    ### 💡 الفكرة الأساسية
    
    عندما يكتب المستخدم أمراً مثل:
    - "كيف الطقس في الرياض؟" ← النظام يفهم أنه يريد **get_weather**
    - "حول 500 ريال لمحمد" ← النظام يفهم أنه يريد **transfer_money**
    - "احجز موعد مع طبيب" ← النظام يفهم أنه يريد **book_doctor_appointment**
    
    ### 🔬 التطبيقات العملية
    
    - **المساعدات الصوتية الذكية** (مثل Siri و Alexa بالعربي)
    - **روبوتات المحادثة (Chatbots)** لخدمة العملاء
    - **أنظمة أتمتة المهام** في التطبيقات
    - **تحليل نوايا المستخدمين** في منصات التواصل
    """)

with st.expander("🔧 كيف يعمل النظام؟ (الشرح التقني)"):
    st.markdown("""
    ### 📊 المرحلة الأولى: تحميل البيانات
    
    ```python
    dataset = load_dataset("HeshamHaroon/Arabic_Function_Calling", split="train")
    ```
    
    نستخدم مجموعة بيانات من **Hugging Face** تحتوي على آلاف الأمثلة من الأوامر العربية 
    مع تصنيفاتها الصحيحة.
    
    ---
    
    ### 🔤 المرحلة الثانية: تحويل النص إلى أرقام (TF-IDF)
    
    ```python
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    ```
    
    **TF-IDF** هي تقنية لتحويل النصوص إلى متجهات رقمية:
    
    | المصطلح | الشرح |
    |---------|-------|
    | **TF (Term Frequency)** | كم مرة ظهرت الكلمة في النص |
    | **IDF (Inverse Document Frequency)** | أهمية الكلمة (الكلمات النادرة أهم) |
    
    **مثال:** كلمة "طقس" لها وزن عالي في جمل الطقس لأنها مميزة، بينما كلمة "في" لها وزن منخفض لأنها شائعة.
    
    ---
    
    ### 🧠 المرحلة الثالثة: تدريب النموذج (LinearSVC)
    
    ```python
    model = LinearSVC()
    model.fit(X, labels)
    ```
    
    **Linear Support Vector Classifier** هو خوارزمية تصنيف تعمل على:
    
    1. **رسم حدود فاصلة** بين الفئات المختلفة في فضاء متعدد الأبعاد
    2. **تعظيم الهامش** (المسافة) بين الفئات للحصول على أفضل فصل
    3. **التعلم من الأمثلة** لتصنيف النصوص الجديدة
    
    ---
    
    ### 🎯 المرحلة الرابعة: التنبؤ
    
    ```python
    X_test = vectorizer.transform([user_input])
    prediction = model.predict(X_test)
    ```
    
    عند إدخال نص جديد:
    1. يتم تحويله إلى متجه رقمي بنفس طريقة التدريب
    2. النموذج يحدد أقرب فئة له بناءً على ما تعلمه
    """)

with st.expander("📈 لماذا اخترنا هذه التقنيات؟"):
    st.markdown("""
    ### ✅ مميزات TF-IDF
    
    | الميزة | الشرح |
    |--------|-------|
    | **بسيط وسريع** | لا يحتاج موارد حاسوبية كبيرة |
    | **فعال للنصوص القصيرة** | مثالي للأوامر والجمل القصيرة |
    | **قابل للتفسير** | يمكن فهم سبب التصنيف |
    
    ### ✅ مميزات LinearSVC
    
    | الميزة | الشرح |
    |--------|-------|
    | **دقة عالية** | خاصة مع البيانات عالية الأبعاد |
    | **سريع في التدريب** | مناسب للتطبيقات الفورية |
    | **يعمل جيداً مع TF-IDF** | تكامل ممتاز |
    
    ### ⚠️ البدائل الممكنة
    
    - **BERT العربي (AraBERT)**: أدق لكن أبطأ وأثقل
    - **Naive Bayes**: أبسط لكن أقل دقة
    - **Neural Networks**: تحتاج بيانات أكثر
    """)

st.markdown("---")

# Load model
with st.spinner("⏳ جاري تحميل وتدريب النموذج..."):
    classifier = load_model()
    model_info = classifier.get_model_info()

# Model stats
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("📊 عدد بيانات التدريب", f"{model_info['num_samples']:,}")
with col2:
    st.metric("🏷️ عدد التصنيفات", model_info['num_classes'])
with col3:
    st.metric("🔧 الخوارزمية", model_info['algorithm'])
with col4:
    removed = model_info.get('num_samples_removed', 0)
    st.metric("🧹 بيانات تم تنظيفها", f"{removed:,}", 
              delta=f"-{(removed/model_info['num_samples_original']*100):.1f}%" if model_info['num_samples_original'] > 0 else "0%")

st.markdown("---")

# Available functions
st.subheader("🏷️ التصنيفات المتاحة")
st.markdown("يمكن للنظام التعرف على الأوامر التالية:")

class_names = classifier.get_class_names()

# Display in a nice grid
num_cols = 4
cols = st.columns(num_cols)
for i, func_name in enumerate(class_names):
    with cols[i % num_cols]:
        st.markdown(f"✓ `{func_name}`")

st.markdown("---")

# User input
st.subheader("🎮 جرّب النظام")

user_input = st.text_input("✍️ اكتب أمراً بالعربي:", placeholder="مثال: كيف الطقس في جدة؟")

if user_input:
    prediction = classifier.predict(user_input)
    st.success(f"### 🔹 الدالة المتوقعة: `{prediction}`")
    
    # Result explanation
    with st.expander("💡 كيف توصل النظام لهذه النتيجة؟"):
        st.markdown(f"""
        1. **النص المدخل:** "{user_input}"
        2. **التحويل:** تم تحويل النص إلى متجه رقمي باستخدام TF-IDF
        3. **التصنيف:** النموذج قارن المتجه مع ما تعلمه من {model_info['num_samples']:,} مثال
        4. **النتيجة:** أقرب تصنيف هو `{prediction}`
        """)

# Examples
st.markdown("---")
st.subheader("📝 أمثلة للتجربة")

examples = {
    "set_reminder": "أريد إنشاء تذكير باجتماع الساعة 3",
    "translate_text": "ترجم هذه الجملة للإنجليزي",
    "transfer_money": "حول 500 ريال لمحمد",
    "get_weather": "كيف الطقس في الرياض؟",
    "book_doctor_appointment": "احجز موعد مع طبيب أسنان",
    "track_shipment": "تتبع الشحنة رقم 123456",
    "calculate_loan": "احسب قرض بقيمة 100000 ريال",
}

cols = st.columns(3)
for i, (func, example) in enumerate(examples.items()):
    with cols[i % 3]:
        st.code(example, language=None)
        st.caption(f"← `{func}`")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>🎓 مشروع تطبيقي لمادة تعلم الآلة</p>
    <p>تم بناؤه باستخدام: Python • Streamlit • Scikit-learn • Hugging Face</p>
</div>
""", unsafe_allow_html=True)
