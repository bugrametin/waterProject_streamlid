import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import datetime
import os


st.set_page_config(page_title="Su Kalitesi Analizi", layout="wide")

st.title("💧 Gerçek Veri ile Su Kalitesi Analizi")
st.markdown("Bu proje, indirilen **Water Potability** (Su İçilebilirliği) veri seti kullanılarak hazırlanmıştır.")


@st.cache_data
def load_data():
    csv_file = "water_potability.csv"
    
   
    if not os.path.exists(csv_file):
        st.error(f"⚠️ '{csv_file}' dosyası bulunamadı!")
        st.warning("Lütfen 'water_potability.csv' dosyasını indirip bu python dosyasının yanına koyun.")
        st.stop() 
        return None

    df = pd.read_csv(csv_file)
    
 
    df = df.dropna()
    
 
    np.random.seed(42)
    df['Source_Type'] = np.random.choice(['Nehir', 'Göl', 'Yeraltı Suyu', 'Kaynak', 'Baraj'], size=len(df))
    

    start_date = datetime.date(2023, 1, 1)
    date_list = [start_date + datetime.timedelta(days=np.random.randint(0, 730)) for _ in range(len(df))]
    df['Sample_Date'] = date_list
    
   
    df['Sample_Date'] = pd.to_datetime(df['Sample_Date'])
    
    return df

with st.spinner('Veriler yükleniyor...'):
    df = load_data()

if df is not None:
   
    df['Pollution_Index'] = (df['Solids'] * df['Turbidity']) / 1000 
    
    #  1
    st.header("1. Veri Seti Örneği")
    st.dataframe(df.head(10))

    #  2
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"Temizlenmiş Gözlem Sayısı: {df.shape[0]}")
    with col2:
        st.info(f"Değişken Sayısı: {df.shape[1]}")

    #  3
    st.header("3. Su Kaynaklarının Dağılımı")
    fig_pie = px.pie(df, names='Source_Type', title='Numunelerin Alındığı Kaynaklar', hole=0.3)
    st.plotly_chart(fig_pie)

    # 4
    st.header("4. Kaynaklara Göre Ortalama pH")
    avg_ph = df.groupby('Source_Type')['ph'].mean().sort_values(ascending=False).reset_index()
    fig_bar = px.bar(avg_ph, x='Source_Type', y='ph', color='ph', range_y=[0, 14])
    st.plotly_chart(fig_bar)

    #  5
    st.header("5. Sülfat ve Sertlik İlişkisi")
    fig_scatter = px.scatter(df, x='Sulfate', y='Hardness', color='Potability', opacity=0.5)
    st.plotly_chart(fig_scatter)

    #  6
    st.header("6. pH Dağılımı")
    fig_hist = px.histogram(df, x='ph', nbins=50, color_discrete_sequence=['green'])
    st.plotly_chart(fig_hist, key="hist_main")

    #7
    st.header("7. Zamana Göre Analiz Sayıları")
    
    
    daily_counts = df.set_index('Sample_Date').resample('M').size().reset_index(name='Count')
    
    fig_line = px.line(daily_counts, x='Sample_Date', y='Count', markers=True)
    st.plotly_chart(fig_line)

    st.markdown("---")
    st.header("İleri Seviye Analizler (PCA & ML)")

   
    numeric_cols = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
    available_cols = [c for c in numeric_cols if c in df.columns]
    
    x = df[available_cols]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    
    pca = PCA(n_components=2)
    components = pca.fit_transform(x_scaled)
    pca_df = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
    pca_df['Durum'] = df['Potability'].apply(lambda x: 'İçilebilir' if x==1 else 'İçilemez').values
    
    fig_pca = px.scatter(pca_df, x='PC1', y='PC2', color='Durum', title="PCA Analizi")
    st.plotly_chart(fig_pca, key="pca_main")

    # 10
    st.subheader("10. Özellik Korelasyonu")
    corr = df.corr(numeric_only=True) # numeric_only=True hatayı engeller
    st.bar_chart(corr['Potability'].drop('Potability'))

    # 11.
    st.subheader("11. Makine Öğrenmesi (Random Forest)")
    
    if st.button("Modeli Eğit"):
        with st.spinner("Model eğitiliyor..."):
            X = df[available_cols]
            y = df['Potability']
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            rf = RandomForestRegressor(n_estimators=50, random_state=42)
            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_test)
            
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            st.success(f"Eğitim Tamamlandı! R2 Skoru: {r2:.4f}, MAE: {mae:.4f}")

    # 12
    st.markdown("---")
    st.header("12. Yönetici Paneli")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.plotly_chart(fig_hist, use_container_width=True, key="dash_hist")
    with col_d2:
        st.plotly_chart(fig_pca, use_container_width=True, key="dash_pca")