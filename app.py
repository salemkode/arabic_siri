import streamlit as st
from ai_model import create_and_train_model
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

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

# Data Analysis & Visualizations
st.subheader("📊 تحليل البيانات والـ Visualizations")

# Get data for analysis
df = classifier.get_data_analysis()
outlier_stats = classifier.get_outlier_stats()

# Check if data is available
if df.empty:
    st.warning("لا توجد بيانات متاحة للتحليل")
    st.stop()

# Create tabs for different visualizations
tab1, tab2, tab3, tab4 = st.tabs(["📈 توزيع التصنيفات", "📏 توزيع طول النصوص", "🔍 اكتشاف Outliers (IQR)", "📐 اكتشاف Outliers (Z-Score)"])

with tab1:
    st.markdown("### توزيع عدد العينات لكل تصنيف")
    
    # Class distribution
    class_counts = df['label'].value_counts().reset_index()
    class_counts.columns = ['Function', 'Count']
    
    fig1 = px.bar(class_counts, x='Function', y='Count', 
                  title='Class Distribution',
                  color='Count',
                  color_continuous_scale='viridis')
    fig1.update_layout(xaxis_tickangle=-45, height=500)
    st.plotly_chart(fig1, use_container_width=True)
    
    # Show top 10 classes
    st.markdown("#### أكثر 10 تصنيفات شيوعاً:")
    col1, col2 = st.columns([2, 1])
    with col1:
        fig2 = px.pie(class_counts.head(10), names='Function', values='Count',
                      title='Top 10 Functions')
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.dataframe(class_counts.head(10), height=400)

with tab2:
    st.markdown("### توزيع طول النصوص")
    
    # Text length distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig3 = px.histogram(df, x='text_length', nbins=50,
                           title='Text Length Distribution',
                           labels={'text_length': 'عدد الأحرف', 'count': 'التكرار'})
        fig3.update_traces(marker_color='skyblue')
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        fig4 = px.box(df, y='text_length',
                     title='Text Length Boxplot',
                     labels={'text_length': 'عدد الأحرف'})
        st.plotly_chart(fig4, use_container_width=True)
    
    # Statistics
    st.markdown("#### إحصائيات طول النصوص:")
    stats_col1, stats_col2, stats_col3, stats_col4, stats_col5 = st.columns(5)
    with stats_col1:
        st.metric("المتوسط", f"{df['text_length'].mean():.1f}")
    with stats_col2:
        st.metric("الوسيط", f"{df['text_length'].median():.1f}")
    with stats_col3:
        st.metric("الحد الأدنى", f"{df['text_length'].min()}")
    with stats_col4:
        st.metric("الحد الأقصى", f"{df['text_length'].max()}")
    with stats_col5:
        st.metric("الانحراف المعياري", f"{df['text_length'].std():.1f}")

with tab3:
    st.markdown("### اكتشاف Outliers باستخدام IQR Method")
    
    iqr_stats = outlier_stats.get('iqr', {})
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create boxplot with outlier bounds
        fig5 = go.Figure()
        fig5.add_trace(go.Box(y=df['text_length'], name='Text Length',
                             boxmean='sd', marker_color='lightblue'))
        
        # Add horizontal lines for bounds
        fig5.add_hline(y=iqr_stats.get('lower_bound', 0), 
                      line_dash="dash", line_color="red",
                      annotation_text=f"Lower Bound: {iqr_stats.get('lower_bound', 0):.1f}")
        fig5.add_hline(y=iqr_stats.get('upper_bound', 0), 
                      line_dash="dash", line_color="red",
                      annotation_text=f"Upper Bound: {iqr_stats.get('upper_bound', 0):.1f}")
        
        fig5.update_layout(title='Boxplot with IQR Outlier Bounds',
                          yaxis_title='Text Length',
                          height=500)
        st.plotly_chart(fig5, use_container_width=True)
    
    with col2:
        st.markdown("#### IQR Statistics:")
        st.metric("Q1 (25%)", f"{iqr_stats.get('q1', 0):.1f}")
        st.metric("Q3 (75%)", f"{iqr_stats.get('q3', 0):.1f}")
        st.metric("IQR", f"{iqr_stats.get('iqr', 0):.1f}")
        st.metric("Lower Bound", f"{iqr_stats.get('lower_bound', 0):.1f}")
        st.metric("Upper Bound", f"{iqr_stats.get('upper_bound', 0):.1f}")
        st.metric("عدد Outliers", f"{iqr_stats.get('num_outliers', 0):,}")
        st.metric("نسبة Outliers", f"{iqr_stats.get('outlier_percentage', 0):.2f}%")
    
    st.info("""
    **📖 شرح IQR Method:**
    - IQR = Q3 - Q1 (المدى الربيعي)
    - Lower Bound = Q1 - 1.5 × IQR
    - Upper Bound = Q3 + 1.5 × IQR
    - أي قيمة خارج هذه الحدود تعتبر outlier
    """)

with tab4:
    st.markdown("### اكتشاف Outliers باستخدام Z-Score Method")
    
    zscore_stats = outlier_stats.get('zscore', {})
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Calculate z-scores for visualization
        from scipy import stats as scipy_stats
        lengths = df['text_length'].values
        z_scores = np.abs(scipy_stats.zscore(lengths))
        
        df_zscore = pd.DataFrame({
            'index': range(len(lengths)),
            'text_length': lengths,
            'z_score': z_scores,
            'is_outlier': z_scores > zscore_stats.get('threshold', 3.0)
        })
        
        fig6 = px.scatter(df_zscore, x='index', y='z_score',
                         color='is_outlier',
                         title='Z-Score Analysis',
                         labels={'index': 'Sample Index', 'z_score': 'Z-Score'},
                         color_discrete_map={True: 'red', False: 'blue'})
        
        fig6.add_hline(y=zscore_stats.get('threshold', 3.0), 
                      line_dash="dash", line_color="red",
                      annotation_text=f"Threshold: {zscore_stats.get('threshold', 3.0)}")
        
        fig6.update_layout(height=500)
        st.plotly_chart(fig6, use_container_width=True)
    
    with col2:
        st.markdown("#### Z-Score Statistics:")
        st.metric("Mean", f"{zscore_stats.get('mean', 0):.1f}")
        st.metric("Std Dev", f"{zscore_stats.get('std', 0):.1f}")
        st.metric("Threshold", f"{zscore_stats.get('threshold', 3.0)}")
        st.metric("عدد Outliers", f"{zscore_stats.get('num_outliers', 0):,}")
        st.metric("نسبة Outliers", f"{zscore_stats.get('outlier_percentage', 0):.2f}%")
    
    st.info("""
    **📖 شرح Z-Score Method:**
    - Z-Score = (x - μ) / σ
    - μ = المتوسط الحسابي
    - σ = الانحراف المعياري
    - القيم التي Z-Score لها > 3 تعتبر outliers
    """)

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
