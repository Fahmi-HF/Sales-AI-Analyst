import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import calendar
import joblib
from io import BytesIO

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Sales AI Analyst",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
# Menggunakan variabel CSS Streamlit agar warna adaptif (Light/Dark Mode friendly)
st.markdown("""
<style>
    .big-font { font-size:20px !important; }
    .stButton>button { width: 100%; border-radius: 10px; }
    
    /* Card Style yang Adaptif */
    .metric-card { 
        background-color: var(--secondary-background-color); 
        padding: 20px; 
        border-radius: 10px; 
        text-align: center;
        border: 1px solid var(--text-color-20); /* Border tipis */
    }
    
    /* Insight Box Style yang Lebih Modern & Dark Mode Friendly */
    .insight-box { 
        background-color: rgba(0, 123, 255, 0.1); /* Biru transparan, aman di dark/light */
        padding: 20px; 
        border-radius: 12px; 
        border-left: 6px solid #007BFF; 
        margin-bottom: 25px;
        color: var(--text-color); /* Warna teks mengikuti tema */
    }
    
    .insight-title {
        font-weight: bold;
        font-size: 1.2rem;
        margin-bottom: 10px;
        color: #007BFF; /* Judul tetap biru */
    }
    
    .insight-value {
        font-size: 1.1rem;
    }
    
    /* List styling */
    .insight-list {
        margin-top: 10px;
        padding-left: 20px;
    }
    .insight-list li {
        margin-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL & ARTIFACTS ---
@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load('universal_model.pkl')
        features = joblib.load('model_features.pkl')
        return model, features, None
    except FileNotFoundError:
        return None, None, "File 'universal_model.pkl' atau 'model_features.pkl' tidak ditemukan."
    except Exception as e:
        return None, None, str(e)

loaded_model, feature_names, load_error = load_model_artifacts()

# --- STATE MANAGEMENT ---
if 'data_ready' not in st.session_state:
    st.session_state['data_ready'] = False
if 'processed_data' not in st.session_state:
    st.session_state['processed_data'] = None

# --- UTILS ---
def convert_df(df):
    return df.to_csv(index=False).encode('utf-8')

def validate_input(df, col_date, col_rev, col_qty):
    errors = []
    sample_rev = pd.to_numeric(df[col_rev].head(100), errors='coerce')
    if sample_rev.isna().sum() > 50:
        errors.append(f"⚠️ Kolom **'{col_rev}'** berisi teks. Pilih kolom Harga yang benar.")
    sample_qty = pd.to_numeric(df[col_qty].head(100), errors='coerce')
    if sample_qty.isna().sum() > 50:
        errors.append(f"⚠️ Kolom **'{col_qty}'** bukan angka.")
    try:
        pd.to_datetime(df[col_date].head(100), errors='raise')
    except:
        errors.append(f"⚠️ Kolom **'{col_date}'** bukan format tanggal.")
    return errors

# --- CORE PROCESSING ---
@st.cache_data
def process_data(df_input, col_mapping):
    try:
        selected_columns = [col_mapping['date'], col_mapping['product'], col_mapping['revenue'], col_mapping['qty']]
        df = df_input[selected_columns].copy()
        df.columns = ['order_date', 'product', 'price_each', 'quantity_ordered'] 

        df['price_each'] = pd.to_numeric(df['price_each'], errors='coerce').fillna(0)
        df['quantity_ordered'] = pd.to_numeric(df['quantity_ordered'], errors='coerce').fillna(0)
        df['turnover'] = df['price_each'] * df['quantity_ordered']
        df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
        df = df.dropna(subset=['order_date'])
        
        # Outlier Removal
        Q1 = df['turnover'].quantile(0.25)
        Q3 = df['turnover'].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df['turnover'] >= (Q1 - 1.5 * IQR)) & (df['turnover'] <= (Q3 + 1.5 * IQR))]

        df['year'] = df['order_date'].dt.year
        df['month_val'] = df['order_date'].dt.month
        df['date_only'] = df['order_date'].dt.date
        
        # Mapping Harga Rata-rata per Produk
        product_price_map = df.groupby('product')['price_each'].mean().to_dict()
        
        # Aggregation
        df_daily = df.groupby(['date_only', 'product']).agg({
            'turnover': 'sum', 
            'quantity_ordered': 'sum',
            'price_each': 'mean' 
        }).reset_index()
        
        df_daily['order_date'] = pd.to_datetime(df_daily['date_only'])
        
        # Generate Fitur Waktu
        df_daily['day'] = df_daily['order_date'].dt.day
        df_daily['month'] = df_daily['order_date'].dt.month
        df_daily['weekday'] = df_daily['order_date'].dt.weekday
        df_daily['is_weekend'] = df_daily['weekday'].apply(lambda x: 1 if x >= 5 else 0)
        df_daily['quarter'] = df_daily['order_date'].dt.quarter
        
        return df, df_daily, product_price_map

    except Exception as e:
        return None, None, str(e)

# --- UI SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Control Panel")
    if load_error:
        st.error(f"❌ Error Model: {load_error}")
        st.stop()

    if st.session_state['data_ready']:
        if st.button("🏁 Reset Analisis", type="primary"):
            st.session_state.clear()
            st.rerun()
        st.divider()

    uploaded_file = st.file_uploader("Upload CSV Data", type=['csv'])
    
    df_raw = None
    if uploaded_file:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"✅ Data Loaded: {len(df_raw)} Rows")
        except:
            st.error("File error.")

if df_raw is not None:
    with st.sidebar:
        st.subheader("Mapping Data")
        cols = df_raw.columns.tolist()
        def guess(key): return next((c for c in cols if any(k in c.lower() for k in key)), cols[0])

        c_date = st.selectbox("Tanggal", cols, index=cols.index(guess(['date', 'tgl', 'time'])))
        c_prod = st.selectbox("Nama Produk", cols, index=cols.index(guess(['prod', 'item', 'nama'])))
        c_rev = st.selectbox("Harga Produk", cols, index=cols.index(guess(['price', 'harga', 'prc'])))
        c_qty = st.selectbox("Kuantitas", cols, index=cols.index(guess(['qty', 'quan', 'jum'])))

        if st.button("🚀 Mulai Analisis AI"):
            errs = validate_input(df_raw, c_date, c_rev, c_qty)
            if errs:
                for e in errs: st.error(e)
            else:
                with st.spinner("Memproses data & Menyiapkan Model Cerdas..."):
                    res = process_data(df_raw, {'date': c_date, 'product': c_prod, 'revenue': c_rev, 'qty': c_qty})
                    if isinstance(res[2], str): 
                        st.error(res[2])
                    else:
                        st.session_state['processed_data'] = res
                        st.session_state['data_ready'] = True
                        st.rerun()

# --- MAIN CONTENT ---
if st.session_state['data_ready']:
    if len(st.session_state['processed_data']) != 3:
        st.session_state.clear()
        st.rerun()
        
    df, df_daily, product_price_map = st.session_state['processed_data']
    
    st.title("📊 Dashboard Hasil Analisis")
    st.markdown(f"**Dataset:** {uploaded_file.name} | **Total Transaksi Bersih:** {len(df):,}")
    
    tab1, tab2 = st.tabs(["📈 Laporan & Visualisasi", "🔮 Forecasting & AI Insight"])
    
    # === TAB 1: VISUALISASI ===
    with tab1:
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Omzet", f"${df['turnover'].sum():,.0f}")
        col2.metric("Total Item", f"{df['quantity_ordered'].sum():,.0f}")
        col3.metric("Produk Top", df.groupby('product')['quantity_ordered'].sum().idxmax())
        col4.metric("Hari Sibuk", df['order_date'].dt.day_name().mode()[0])
        st.divider()

        # Row 1: Trend & Pie Chart
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Tren Omzet Bulanan")
            trend = df.groupby('month_val')['turnover'].sum().reset_index()
            trend['Bulan'] = trend['month_val'].apply(lambda x: calendar.month_abbr[x] if 1<=x<=12 else str(x))
            fig_trend = px.area(trend, x='Bulan', y='turnover', markers=True, template="plotly_white")
            fig_trend.update_traces(line_color='#00CC96', fillcolor='rgba(0, 204, 150, 0.2)')
            st.plotly_chart(fig_trend, use_container_width=True)
            
            # Download Button Trend
            st.download_button(
                label="⬇️ Download Grafik Tren (HTML)",
                data=fig_trend.to_html(),
                file_name="grafik_tren_omzet.html",
                mime="text/html",
                key="dl_trend",
                use_container_width=True
            )
            
        with c2:
            st.subheader("Komposisi Omzet")
            top = df.groupby('product')['turnover'].sum().nlargest(5).reset_index()
            fig_pie = px.pie(top, values='turnover', names='product', hole=0.6, color_discrete_sequence=px.colors.qualitative.Prism)
            fig_pie.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Download Button Pie
            st.download_button(
                label="⬇️ Download Grafik Pie (HTML)",
                data=fig_pie.to_html(),
                file_name="grafik_pie_produk.html",
                mime="text/html",
                key="dl_pie",
                use_container_width=True
            )

        st.divider()

        # Row 2: Top Produk Bar & Hari Tersibuk
        c3, c4 = st.columns(2)
        
        with c3:
            st.subheader("🏆 Top 10 Produk Terlaris (Qty)")
            top_prod_qty = df.groupby("product")["quantity_ordered"].sum().sort_values(ascending=False).head(10).reset_index()
            fig_bar_prod = px.bar(
                top_prod_qty, 
                x="quantity_ordered", 
                y="product", 
                orientation='h', 
                text="quantity_ordered", 
                color="quantity_ordered", 
                template="plotly_white",
                color_continuous_scale="Blues"
            )
            fig_bar_prod.update_layout(yaxis={'categoryorder': 'total ascending'}, showlegend=False)
            st.plotly_chart(fig_bar_prod, use_container_width=True)
            
            # Download Button Top Product
            st.download_button(
                label="⬇️ Download Grafik Top Produk (HTML)",
                data=fig_bar_prod.to_html(),
                file_name="grafik_top_produk.html",
                mime="text/html",
                key="dl_top_prod",
                use_container_width=True
            )

        with c4:
            st.subheader("📅 Aktivitas Penjualan per Hari")
            df["day_name"] = df["order_date"].dt.day_name()
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            busy_day = df.groupby("day_name")["quantity_ordered"].sum().reindex(day_order).reset_index()
            fig_bar_day = px.bar(
                busy_day, 
                x="day_name", 
                y="quantity_ordered", 
                text="quantity_ordered", 
                template="plotly_white",
                color="quantity_ordered",
                color_continuous_scale="Oranges"
            )
            fig_bar_day.update_traces(marker_line_width=0)
            st.plotly_chart(fig_bar_day, use_container_width=True)
            
            # Download Button Busy Day
            st.download_button(
                label="⬇️ Download Grafik Hari Sibuk (HTML)",
                data=fig_bar_day.to_html(),
                file_name="grafik_hari_sibuk.html",
                mime="text/html",
                key="dl_busy_day",
                use_container_width=True
            )

    # === TAB 2: FORECASTING + INSIGHT ===
    with tab2:
        st.header("🤖 AI Future Prediction")
        
        col_ctrl, col_chart = st.columns([1, 3])
        
        with col_ctrl:
            target_prod = st.selectbox("Pilih Produk", sorted(product_price_map.keys()))
            months_pred = st.slider("Durasi Prediksi (Bulan)", 1, 12, 3)
        
        if target_prod:
            # 1. DATA HISTORIS
            hist_prod = df_daily[df_daily['product'] == target_prod].sort_values('order_date')
            
            # Calibration Logic
            X_hist = hist_prod[feature_names]
            hist_prod['model_raw_pred'] = loaded_model.predict(X_hist).clip(min=0)
            avg_actual = hist_prod['quantity_ordered'].mean()
            avg_pred = hist_prod['model_raw_pred'].mean()
            calibration_factor = avg_actual / avg_pred if avg_pred > 0 else 1.0
            
            # 2. DATA MASA DEPAN
            last_date = hist_prod['order_date'].max()
            future_dates = [last_date + pd.Timedelta(days=x) for x in range(1, (months_pred*30)+1)]
            future_df = pd.DataFrame({'order_date': future_dates})
            
            # Feature Engineering
            future_df['price_each'] = product_price_map[target_prod]
            future_df['month'] = future_df['order_date'].dt.month
            future_df['day'] = future_df['order_date'].dt.day
            future_df['weekday'] = future_df['order_date'].dt.weekday
            future_df['is_weekend'] = future_df['weekday'].apply(lambda x: 1 if x >= 5 else 0)
            future_df['quarter'] = future_df['order_date'].dt.quarter
            
            # 3. PREDIKSI
            X_fut = future_df[feature_names]
            raw_pred = loaded_model.predict(X_fut).clip(min=0)
            future_df['pred'] = raw_pred * calibration_factor
            
            # Hitung Turnover Prediksi
            future_df['pred_turnover'] = future_df['pred'] * product_price_map[target_prod]
            
            # Aggregasi Bulanan untuk Grafik & Insight
            pred_m = future_df.set_index('order_date').resample('ME')['pred_turnover'].sum().reset_index()
            hist_m = hist_prod.set_index('order_date').resample('ME')['turnover'].sum().reset_index()
            
            # --- AI INSIGHT GENERATOR ---
            # Hitung total omzet histori N bulan terakhir (sesuai durasi prediksi)
            last_n_months_hist = hist_m.tail(months_pred)['turnover'].sum()
            total_pred_turnover = pred_m['pred_turnover'].sum()
            
            # Hitung Persentase Perubahan
            delta = 0
            if last_n_months_hist > 0:
                delta = ((total_pred_turnover - last_n_months_hist) / last_n_months_hist) * 100
            
            trend_icon = "📈" if delta > 0 else "📉"
            trend_text = "Meningkat" if delta > 0 else "Menurun"
            # Warna adaptif untuk dark/light mode menggunakan RGB atau warna aman
            color_style = "color: #00C853;" if delta > 0 else "color: #D50000;" 
            
            with col_chart:
                # 1. INSIGHT (POSISI ATAS - KONTEKS UTAMA)
                # Ditaruh di atas agar user langsung paham kesimpulannya sebelum lihat grafik
                st.markdown(f"""
                <div class='insight-box'>
                    <div class='insight-title'>💡 AI Executive Summary</div>
                    <p class='insight-value'>
                        Dalam <b>{months_pred} bulan ke depan</b>, omzet produk <b>{target_prod}</b> diprediksi 
                        <b><span style='{color_style}'>{trend_text} sebesar {abs(delta):.1f}%</span></b> 
                        dibandingkan periode sebelumnya.
                    </p>
                    <ul class='insight-list'>
                        <li>Total Potensi Pendapatan: <b>${total_pred_turnover:,.0f}</b></li>
                        <li>Rata-rata Pendapatan Bulanan: <b>${pred_m['pred_turnover'].mean():,.0f}</b></li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

                # 2. GRAFIK (POSISI TENGAH - VISUALISASI)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=hist_m['order_date'].tail(12), y=hist_m['turnover'].tail(12), name='History (Real)', line=dict(color='gray')))
                
                # Garis sambung
                cx = [hist_m['order_date'].iloc[-1]] + pred_m['order_date'].tolist()
                cy = [hist_m['turnover'].iloc[-1]] + pred_m['pred_turnover'].tolist()
                
                fig.add_trace(go.Scatter(x=cx, y=cy, name='Prediksi AI', line=dict(color='#007BFF', width=3, dash='dash')))
                fig.update_layout(title=f"Forecast Trend: {target_prod}", template="plotly_white", hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)
                
                # 3. ACTIONS (POSISI BAWAH - DOWNLOAD)
                # Menggunakan use_container_width=True agar tombol rapi memenuhi lebar kolom
                c_dl1, c_dl2 = st.columns(2)
                with c_dl1:
                    st.download_button("⬇️ Download Grafik", fig.to_html(), "forecast.html", "text/html", use_container_width=True)
                with c_dl2:
                    csv_pred = convert_df(pred_m)
                    st.download_button("⬇️ Download Data (CSV)", csv_pred, "prediksi.csv", "text/csv", use_container_width=True)

else:
    st.title("🚀 Sales Intelligence Engine")
    st.markdown("### Ubah Data Penjualan Menjadi Strategi Bisnis dalam Hitungan Detik.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🧹 Auto-Cleaning")
        st.write("Sistem otomatis membersihkan data kotor, duplikat, dan anomali.")
    with col2:
        st.markdown("#### 📊 Instant Dashboard")
        st.write("Visualisasi interaktif tren penjualan dan performa produk.")
    with col3:
        st.markdown("#### 🔮 AI Forecasting")
        st.write("Prediksi omzet masa depan menggunakan Machine Learning canggih.")

    st.divider()

    # --- PANDUAN FORMAT DATA (DIPERJELAS & FOKUS KONTEN) ---
    with st.expander("📚 Panduan Format & Penggunaan (Wajib Baca)", expanded=True):
        st.markdown("""
        ### 📄 Syarat File Dataset (Wajib Dipenuhi)
        Agar Analisis AI berjalan lancar, pastikan file CSV Anda memiliki **4 KOLOM UTAMA** berikut:

        | Nama Kolom (Bebas) | Isi Data (Wajib) | Contoh |
        | :--- | :--- | :--- |
        | **Tanggal** | Tanggal transaksi penjualan | `2024-01-30` atau `30/01/2024` |
        | **Nama Produk** | Nama barang/jasa | `Kemeja Polos`, `Jasa Desain` |
        | **Harga Satuan** | Harga per 1 unit barang (Angka saja) | `150000` (Tanpa 'Rp' atau titik) |
        | **Qty (Jumlah)** | Jumlah barang yang dibeli (Angka) | `2`, `10` |

        > **Catatan Penting:** 
        > * Nama kolom di file CSV Anda **bebas** (misal: "Tgl Transaksi", "Item Name", "Price"), nanti bisa di-set di menu **Mapping Data**.
        > * Pastikan tidak ada simbol mata uang (Rp, $) di kolom Harga.

        ---
        ### 🚀 Cara Menggunakan Aplikasi
        1. **Upload File CSV:** Gunakan tombol upload di menu sebelah kiri.
        2. **Lakukan Mapping:** Pilih nama kolom dari file Anda yang sesuai dengan 4 kategori di atas (Tanggal, Produk, Harga, Qty).
        3. **Eksekusi:** Klik tombol **"Mulai Analisis AI"**.
        """)
        
    st.markdown("---")
    st.caption("🔒 Data diproses lokal sementara.")