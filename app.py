import time
import numpy as np
import pandas as pd
import streamlit as st

from core_lfgwc import (
    DEFAULT_SHEET_ID,
    DEFAULT_SHEET_NAME,
    MAPPING_KAB_DEFAULT,
    PALET_KLASTER,
    bangun_W_dstd,
    bangun_matriks_spasial,
    buat_pdf_panduan_gui,
    buat_profil_klaster,
    bulat4,
    ekspor_paket_excel,
    ekstrak_url_gsheet,
    hitung_pra_pemrosesan,
    hitung_semua_indeks_validitas,
    jalankan_lfgwc,
    jalankan_psov,
    muat_data_spasial_sulawesi,
    plot_konvergensi_fitnes,
    plot_peta_klaster,
    validasi_dan_integrasi_data,
)

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA TIPOGRAFI AKADEMIS
# ==============================================================================
st.set_page_config(
    page_title="Sistem Klaster Spasial LFGWC & LFGWC-PSO-V — Pulau Sulawesi",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Source+Serif+4:wght@600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1E293B;
    }
    h1, h2, h3, .academic-title {
        font-family: 'Source Serif 4', Georgia, serif !important;
        color: #0F294A;
        letter-spacing: -0.01em;
    }
    .header-banner {
        background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
        border: 1px solid #CBD5E1;
        border-left: 6px solid #1B365D;
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1B365D;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 41, 74, 0.04);
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .metric-value {
        font-family: 'Source Serif 4', serif;
        font-size: 1.5rem;
        font-weight: 700;
        color: #0F294A;
        margin-top: 0.15rem;
    }
    .cluster-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .swatch-box {
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: 3px;
        margin-right: 6px;
        vertical-align: middle;
        border: 1px solid #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# INISIALISASI SESSION STATE & CACHE SPASIAL
# ==============================================================================
if "df_input_aktif" not in st.session_state:
    st.session_state["df_input_aktif"] = None
if "sumber_data_label" not in st.session_state:
    st.session_state["sumber_data_label"] = "Belum ada data dimuat"
if "koreksi_nama_manual" not in st.session_state:
    st.session_state["koreksi_nama_manual"] = {}
if "hasil_terakhir" not in st.session_state:
    st.session_state["hasil_terakhir"] = None
if "riwayat_perbandingan" not in st.session_state:
    st.session_state["riwayat_perbandingan"] = []


@st.cache_data(show_spinner=False)
def get_peta_sulawesi_cached():
    return muat_data_spasial_sulawesi()


@st.cache_data(show_spinner=False)
def get_template_excel_bytes():
    df_tpl = pd.DataFrame(
        {
            "Provinsi": ["Gorontalo", "Sulawesi Selatan", "Sulawesi Tengah"],
            "Kab/Kota": ["Boalemo", "Kota Makassar", "Morowali"],
            "X1": [68.50, 83.20, 72.10],
            "X2": [14.20, 4.50, 12.30],
            "X3": [8.15, 11.40, 8.90],
        }
    )
    return ekspor_paket_excel({"Template_Sulawesi": df_tpl})


# ==============================================================================
# HEADER UTAMA APLIKASI
# ==============================================================================
st.markdown(
    """
    <div class="header-banner">
        <div style="font-size:0.8rem; font-weight:600; color:#1B365D; text-transform:uppercase; letter-spacing:0.05em;">
            Sistem Komputasi Statistik Spasial • Wilayah Pulau Sulawesi
        </div>
        <h1 style="margin:0.2rem 0 0.35rem 0; font-size:1.75rem;">
            Analisis Klaster Spasial LFGWC & LFGWC-PSO-V
        </h1>
        <div style="font-size:0.92rem; color:#475569;">
            <i>Local Fuzzy Geographically Weighted Clustering</i> dengan Optimasi Pusat Klaster <i>Particle Swarm Optimization</i> (PSO-V)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Muat data spasial Sulawesi (cached)
with st.spinner("Memuat batas administrasi 81 Kabupaten/Kota Pulau Sulawesi..."):
    peta_sulawesi, info_peta = get_peta_sulawesi_cached()

# ==============================================================================
# SIDEBAR: SUMBER DATA & FORM PARAMETER EKSEKUSI
# ==============================================================================
with st.sidebar:
    st.markdown("### 1. Sumber Data Variabel")
    sumber_opsi = st.radio(
        "Pilih metode input data:",
        [
            "Data Default Skripsi (81 Kab/Kota)",
            "Link Google Spreadsheet (Publik)",
            "Unggah File Excel / CSV",
        ],
        index=0,
    )

    if sumber_opsi == "Data Default Skripsi (81 Kab/Kota)":
        if st.button("📥 Muat Data Default Skripsi", use_container_width=True, type="primary"):
            try:
                url_def = ekstrak_url_gsheet(DEFAULT_SHEET_ID, DEFAULT_SHEET_NAME)
                df_loaded = pd.read_csv(url_def)
                st.session_state["df_input_aktif"] = df_loaded
                st.session_state["sumber_data_label"] = "Data Default Skripsi (Google Spreadsheet)"
                st.session_state["koreksi_nama_manual"] = {}
                st.success("Data default skripsi berhasil dimuat.")
            except Exception as e:
                st.error(f"Gagal memuat Google Spreadsheet default: {e}")

    elif sumber_opsi == "Link Google Spreadsheet (Publik)":
        link_gsheet = st.text_input(
            "Tempel tautan Google Spreadsheet:",
            placeholder="https://docs.google.com/spreadsheets/d/...",
            help="Pastikan akses berbagi disetel ke 'Siapa saja yang memiliki link (Pelihat)'.",
        )
        nama_sheet_in = st.text_input("Nama Sheet (opsional jika link tanpa gid):", value="Sulawesi")
        if st.button("🔗 Ambil Data dari Link", use_container_width=True, type="primary"):
            if not link_gsheet.strip():
                st.warning("Masukkan tautan atau ID Google Spreadsheet terlebih dahulu.")
            else:
                try:
                    url_csv = ekstrak_url_gsheet(link_gsheet, nama_sheet_in.strip() or "Sheet1")
                    df_loaded = pd.read_csv(url_csv)
                    st.session_state["df_input_aktif"] = df_loaded
                    st.session_state["sumber_data_label"] = "Google Spreadsheet Eksternal"
                    st.session_state["koreksi_nama_manual"] = {}
                    st.success("Data dari Google Spreadsheet berhasil dimuat.")
                except Exception as e:
                    st.error(f"Gagal membaca spreadsheet: {e}")

    else:
        file_up = st.file_uploader("Unggah file (.xlsx atau .csv):", type=["xlsx", "csv"])
        st.download_button(
            "📄 Unduh Template Format Excel",
            data=get_template_excel_bytes(),
            file_name="Template_Input_Sulawesi.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        if file_up is not None:
            try:
                df_loaded = (
                    pd.read_csv(file_up)
                    if file_up.name.lower().endswith(".csv")
                    else pd.read_excel(file_up)
                )
                st.session_state["df_input_aktif"] = df_loaded
                st.session_state["sumber_data_label"] = f"File Unggahan ({file_up.name})"
                st.session_state["koreksi_nama_manual"] = {}
                st.success(f"File '{file_up.name}' berhasil dimuat.")
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")

    st.divider()

    # ==========================================================================
    # FORM PARAMETER MODEL (st.form AGAR TIDAK RE-RUN SAAT UBAH SLIDER)
    # ==========================================================================
    st.markdown("### 2. Konfigurasi & Parameter Uji")
    with st.form("form_parameter_analisis"):
        jenis_data = st.radio(
            "Cakupan Observasi:",
            ["Data Populasi (Sensus)", "Data Sampel (Aktifkan Uji KMO)"],
            index=0,
            help="Pilih 'Data Sampel' apabila wilayah yang dianalisis merupakan sebagian dari 81 Kab/Kota Sulawesi.",
        )

        metode_analisis = st.selectbox(
            "Metode Klasterisasi:",
            ["LFGWC-PSO-V (Hibrida Optimasi)", "LFGWC Saja (Tanpa PSO-V)"],
            index=0,
        )

        st.markdown("**Parameter Spasial & LFGWC**")
        c_klaster = st.number_input("Jumlah Klaster (c):", min_value=2, max_value=15, value=7, step=1)
        m_fuzz = st.number_input("Pembobot Fuzzy (m):", min_value=1.1, max_value=5.0, value=2.0, step=0.1)
        beta_val = st.slider(
            "Bobot Spasial (beta):",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help="Bobot non-spasial alpha = 1 - beta.",
        )
        mode_dthr = st.selectbox(
            "Ambang Batas Jarak (d_thr):",
            ["Optimal (Otomatis dari Jarak Tetangga Terdekat)", "Input Manual (km)"],
            index=0,
        )
        dthr_manual_km = st.number_input(
            "Nilai d_thr Manual (km):",
            min_value=10.0,
            max_value=1000.0,
            value=100.0,
            step=5.0,
            disabled=(mode_dthr != "Input Manual (km)"),
        )
        eps_lfgwc = st.select_slider(
            "Toleransi Konvergensi LFGWC (epsilon):",
            options=[1e-4, 1e-5, 1e-6, 1e-7],
            value=1e-6,
            format_func=lambda x: f"{x:.0e}",
        )
        max_iter_lfgwc = st.number_input("Maksimum Iterasi LFGWC:", min_value=100, max_value=50000, value=10000, step=500)

        st.markdown("**Parameter Optimasi PSO-V**")
        n_pop = st.number_input("Jumlah Partikel (N_pop):", min_value=20, max_value=5000, value=1000, step=50)
        delta_val = st.slider("Koefisien Kecepatan Maks (delta):", min_value=0.05, max_value=1.0, value=0.25, step=0.05)
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            omega_0 = st.number_input("Inersia Awal (w0):", min_value=0.1, max_value=1.5, value=0.9, step=0.05)
            phi_1 = st.number_input("Kognitif (phi_1):", min_value=0.1, max_value=4.0, value=2.0, step=0.1)
        with col_w2:
            omega_max = st.number_input("Inersia Akhir (w_max):", min_value=0.05, max_value=1.0, value=0.4, step=0.05)
            phi_2 = st.number_input("Sosial (phi_2):", min_value=0.1, max_value=4.0, value=2.0, step=0.1)

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            max_iter_pso = st.number_input("Maks Iterasi PSO:", min_value=50, max_value=20000, value=10000, step=500)
        with col_p2:
            max_stagnan_pso = st.number_input("Batas Stagnan:", min_value=10, max_value=1000, value=100, step=10)

        random_seed = st.number_input("Random Seed:", min_value=0, max_value=999999999999999, value=24050123130059, step=1)

        tombol_eksekusi = st.form_submit_button("🚀 Jalankan Analisis Klaster", use_container_width=True, type="primary")

    st.divider()
    st.markdown("**Palet Warna Klaster Aktif**")
    swatches_html = "".join(
        f'<span style="display:inline-block; margin:2px 6px 2px 0; font-size:0.78rem;">'
        f'<span class="swatch-box" style="background:{PALET_KLASTER[i]};"></span>K{i+1}</span>'
        for i in range(min(int(c_klaster), len(PALET_KLASTER)))
    )
    st.markdown(swatches_html, unsafe_allow_html=True)

# ==============================================================================
# VALIDASI INPUT OTOMATIS SEBELUM EKSEKUSI
# ==============================================================================
if st.session_state["df_input_aktif"] is None:
    st.info(
        "Silakan pilih sumber data pada panel sebelah kiri (klik **Muat Data Default Skripsi**, masukkan tautan Google Spreadsheet, "
        "atau unggah file Excel/CSV) untuk memulai validasi dan analisis."
    )
    # Tetap tampilkan tab Panduan & Glosarium agar dapat dibaca kapan saja
    with st.expander("📖 Buka Petunjuk Penggunaan & Glosarium Akademis"):
        st.download_button(
            "⬇️ Unduh Buku Panduan Pengguna (PDF)",
            data=buat_pdf_panduan_gui(),
            file_name="Panduan_Penggunaan_GUI_LFGWC_PSOV.pdf",
            mime="application/pdf",
        )
    st.stop()

df_raw_aktif = st.session_state["df_input_aktif"]
hasil_validasi = validasi_dan_integrasi_data(
    df_raw_aktif,
    peta_sulawesi,
    koreksi_manual=st.session_state["koreksi_nama_manual"],
)

# Panel Status Validasi Pra-Eksekusi
with st.container():
    col_info1, col_info2, col_info3 = st.columns([2, 1, 1])
    col_info1.markdown(f"**Sumber Data Aktif:** `{st.session_state['sumber_data_label']}`")
    col_info2.markdown(f"**Baris Input:** `{len(df_raw_aktif)} wilayah`")
    col_info3.markdown(f"**Variabel Terdeteksi:** `{len(hasil_validasi['kolom_variabel'])} variabel`")

    if not hasil_validasi["tabel_penyeragaman"].empty:
        with st.expander("ℹ️ Log Penyeragaman Otomatis Nama Kabupaten/Kota", expanded=False):
            st.dataframe(hasil_validasi["tabel_penyeragaman"], use_container_width=True, hide_index=True)

    for warn_msg in hasil_validasi["warnings"]:
        st.warning(f"⚠️ **Peringatan Data:** {warn_msg}")

    if not hasil_validasi["valid"]:
        for err_msg in hasil_validasi["errors"]:
            st.error(f"❌ **Validasi Gagal:** {err_msg}")

        if not hasil_validasi["tabel_mismatch"].empty:
            st.markdown("#### Perbaikan Nama Kabupaten/Kota yang Tidak Cocok")
            st.caption(
                "Nama wilayah di bawah ini berbeda ejaan dengan peta GeoJSON Pulau Sulawesi. "
                "Klik tombol di bawah untuk menerapkan saran pencocokan otomatis atau sesuaikan pada file sumber."
            )
            st.dataframe(hasil_validasi["tabel_mismatch"], use_container_width=True, hide_index=True)
            if st.button("✨ Terapkan Saran Pencocokan Nama Otomatis"):
                tambahan_map = {}
                for _, row_m in hasil_validasi["tabel_mismatch"].iterrows():
                    saran = row_m["Saran_Nama_Resmi_Peta"]
                    if saran and not saran.startswith("("):
                        tambahan_map[row_m["Kab_Kota_Input"]] = saran
                st.session_state["koreksi_nama_manual"].update(tambahan_map)
                st.rerun()

        if not hasil_validasi["info_missing"].empty:
            st.dataframe(hasil_validasi["info_missing"], use_container_width=True, hide_index=True)

        st.stop()

# Validasi Kewajaran Parameter
df_final = hasil_validasi["df_final"]
kolom_x = hasil_validasi["kolom_variabel"]
n_wilayah = len(df_final)
p_variabel = len(kolom_x)

parameter_valid = True
if c_klaster >= n_wilayah:
    st.error(f"❌ **Parameter Tidak Masuk Akal:** Jumlah klaster ($c = {c_klaster}$) harus lebih kecil dari jumlah wilayah ($n = {n_wilayah}$).")
    parameter_valid = False
elif c_klaster > max(2, n_wilayah // 2):
    st.warning(
        f"⚠️ **Peringatan Jumlah Klaster:** Nilai $c = {c_klaster}$ cukup besar dibandingkan $n = {n_wilayah}$ wilayah "
        f"(batas rekomendasi umum $\\lceil\\sqrt{{n/2}}\\rceil = {int(np.ceil(np.sqrt(n_wilayah / 2)))}$). Risiko terbentuk klaster kosong meningkat."
    )

if n_wilayah <= p_variabel:
    st.error(
        f"❌ **Dimensi Tidak Memenuhi:** Jumlah wilayah ($n = {n_wilayah}$) harus lebih besar dari jumlah variabel ($p = {p_variabel}$) "
        "agar matriks korelasi untuk uji KMO/VIF dapat diinversikan."
    )
    parameter_valid = False

# ==============================================================================
# EKSEKUSI BERTAHAP (STAGED COMPUTATION DENGAN st.status)
# ==============================================================================
if tombol_eksekusi and parameter_valid:
    t_mulai_total = time.time()
    is_populasi = jenis_data == "Data Populasi (Sensus)"
    is_hybrid = metode_analisis == "LFGWC-PSO-V (Hibrida Optimasi)"

    with st.status("Menjalankan tahapan komputasi klasterisasi spasial...", expanded=True) as status_box:
        # Tahap 1: Pra-pemrosesan, Z-Score, KMO (jika sampel), & VIF
        st.write("**Tahap 1/4:** Menghitung statistik deskriptif, standardisasi Z-Score, dan uji asumsi...")
        pra = hitung_pra_pemrosesan(df_final, kolom_x, is_populasi=is_populasi)
        X_std = pra["X_std"]

        # Tahap 2: Matriks Spasial & Bobot Ketetanggaan
        st.write("**Tahap 2/4:** Membangun matriks jarak Euclidean WGS-84 & bobot spasial lokal $W^{(d_{\\text{std}})}$...")
        dist_spasial, d_thr_opt, tabel_dthr = bangun_matriks_spasial(df_final)
        if mode_dthr == "Optimal (Otomatis dari Jarak Tetangga Terdekat)":
            d_thr_dipakai = d_thr_opt
            d_thr_label = f"Optimal ({d_thr_opt:.4f} km)"
        else:
            d_thr_dipakai = float(dthr_manual_km)
            d_thr_label = f"{d_thr_dipakai:.2f} km (Manual)"
        W_dstd = bangun_W_dstd(dist_spasial, d_thr_dipakai)

        # Tahap 3: Optimasi PSO-V (jika metode hibrida)
        t_pso_detik = 0.0
        hasil_pso = None
        if is_hybrid:
            st.write("**Tahap 3/4:** Menjalankan optimasi global PSO-V untuk mencari pusat klaster awal optimal $V^{(0)}$...")
            prog_bar = st.progress(0.0, text="Iterasi PSO-V berjalan...")
            t0_pso = time.time()

            def cb_pso(frac, iter_ke, fit_skrg):
                prog_bar.progress(frac, text=f"PSO-V Iterasi ke-{iter_ke} | Fitnes Gbest = {fit_skrg:.6f}")

            hasil_pso = jalankan_psov(
                X=X_std,
                c=int(c_klaster),
                m=float(m_fuzz),
                N_pop=int(n_pop),
                omega_0=float(omega_0),
                omega_max=float(omega_max),
                phi_1=float(phi_1),
                phi_2=float(phi_2),
                delta_val=float(delta_val),
                MaxIter_PSO=int(max_iter_pso),
                epsilon_PSO=float(eps_lfgwc),
                MaxStagnant_PSO=int(max_stagnan_pso),
                random_seed=int(random_seed),
                progress_callback=cb_pso,
            )
            t_pso_detik = time.time() - t0_pso
            prog_bar.progress(1.0, text=f"PSO-V konvergen pada iterasi ke-{hasil_pso['t_pso']} ({t_pso_detik:.2f} detik).")
        else:
            st.write("**Tahap 3/4:** Mode LFGWC Mandiri dipilih (melewati tahap optimasi PSO-V)...")

        # Tahap 4: Klasterisasi Spasial LFGWC & Indeks Validitas
        st.write("**Tahap 4/4:** Menjalankan iterasi LFGWC, menghitung IFV, dan menyusun profil klaster...")
        t0_lfgwc = time.time()
        hasil_lfgwc = jalankan_lfgwc(
            X=X_std,
            W_dstd=W_dstd,
            c=int(c_klaster),
            beta_val=float(beta_val),
            m=float(m_fuzz),
            epsilon_LFGWC=float(eps_lfgwc),
            MaxIter_LFGWC=int(max_iter_lfgwc),
            V0=hasil_pso["V0"] if is_hybrid else None,
            random_seed=int(random_seed),
        )
        t_lfgwc_detik = time.time() - t0_lfgwc
        waktu_total = time.time() - t_mulai_total

        indeks_val = hitung_semua_indeks_validitas(
            X_std, hasil_lfgwc["U"], hasil_lfgwc["V"], m=float(m_fuzz)
        )

        # Susun tabel Centroid (PSO V0 & LFGWC Akhir Z-Score + Skala Asli)
        nama_klaster = [f"Klaster {k}" for k in range(1, int(c_klaster) + 1)]
        V0_z = hasil_lfgwc["V0"]
        V0_asli = V0_z * pra["sigma_vec"].T + pra["mu_vec"].T

        V_akhir_z = hasil_lfgwc["V"]
        V_akhir_asli = V_akhir_z * pra["sigma_vec"].T + pra["mu_vec"].T

        tabel_V0_z = bulat4(pd.DataFrame(V0_z, columns=kolom_x))
        tabel_V0_z.insert(0, "Klaster", nama_klaster)

        tabel_V0_asli = bulat4(pd.DataFrame(V0_asli, columns=kolom_x))
        tabel_V0_asli.insert(0, "Klaster", nama_klaster)

        tabel_V_akhir_z = bulat4(pd.DataFrame(V_akhir_z, columns=kolom_x))
        tabel_V_akhir_z.insert(0, "Klaster", nama_klaster)

        tabel_V_akhir_asli = bulat4(pd.DataFrame(V_akhir_asli, columns=kolom_x))
        tabel_V_akhir_asli.insert(0, "Klaster", nama_klaster)

        # Susun tabel keanggotaan & hasil klaster
        df_anggota = pd.DataFrame(
            {
                "Provinsi": df_final["Provinsi"],
                "Kab/Kota": df_final["Kab/Kota"],
                "Klaster": hasil_lfgwc["klaster"],
                "Max_Derajat_Keanggotaan": hasil_lfgwc["max_u"],
            }
        )
        for k in range(int(c_klaster)):
            df_anggota[f"mu''_K{k+1}"] = hasil_lfgwc["U"][:, k]
        tabel_anggota = bulat4(df_anggota)

        tabel_ringkasan = bulat4(
            df_anggota.groupby("Klaster", as_index=False).agg(
                Jumlah_Anggota=("Kab/Kota", "count"),
                Persentase_Wilayah=("Kab/Kota", lambda s: len(s) / n_wilayah * 100.0),
            )
        )

        profil_klaster = buat_profil_klaster(df_anggota, V_akhir_z, V_akhir_asli, kolom_x)
        klaster_aktif = int(df_anggota["Klaster"].nunique())

        rekap_parameter = pd.DataFrame(
            [
                {"Parameter / Metrik": "Metode Analisis", "Nilai": metode_analisis},
                {"Parameter / Metrik": "Cakupan Data", "Nilai": f"{jenis_data} (n = {n_wilayah}, p = {p_variabel})"},
                {"Parameter / Metrik": "Jumlah Klaster (c)", "Nilai": f"{c_klaster} (Aktif: {klaster_aktif}/{c_klaster})"},
                {"Parameter / Metrik": "Pembobot Fuzzy (m)", "Nilai": f"{m_fuzz}"},
                {"Parameter / Metrik": "Bobot Spasial (beta) / Non-Spasial (alpha)", "Nilai": f"beta = {beta_val} | alpha = {1.0 - beta_val:.2f}"},
                {"Parameter / Metrik": "Ambang Batas Jarak (d_thr)", "Nilai": d_thr_label},
                {"Parameter / Metrik": "Parameter PSO-V", "Nilai": f"N_pop={n_pop}, delta={delta_val}, w=[{omega_0}->{omega_max}], phi1={phi_1}, phi2={phi_2}" if is_hybrid else "Tidak digunakan (LFGWC Saja)"},
                {"Parameter / Metrik": "Iterasi Konvergensi PSO-V", "Nilai": str(hasil_pso["t_pso"]) if is_hybrid else "-"},
                {"Parameter / Metrik": "Iterasi Konvergensi LFGWC", "Nilai": str(hasil_lfgwc["t_lfgwc"])},
                {"Parameter / Metrik": "Fitnes Awal -> Fitnes Akhir", "Nilai": f"{hasil_pso['gbest_fit_awal']:.6f} -> {hasil_pso['gbest_fit_akhir']:.6f}" if is_hybrid else f"{hasil_lfgwc['riwayat_lfgwc']['Fitnes_V'].iloc[0]:.6f} -> {hasil_lfgwc['riwayat_lfgwc']['Fitnes_V'].iloc[-1]:.6f}"},
                {"Parameter / Metrik": "Waktu Komputasi Total (detik)", "Nilai": f"{waktu_total:.4f} dtk (PSO: {t_pso_detik:.4f} dtk | LFGWC: {t_lfgwc_detik:.4f} dtk)"},
                {"Parameter / Metrik": "IFV (Index of Fuzzy Validity) [Utama]", "Nilai": f"{indeks_val['IFV']:.4f}"},
                {"Parameter / Metrik": "SD_max / Sigma_D", "Nilai": f"{indeks_val['SD_max']:.4f} / {indeks_val['Sigma_D']:.4f}"},
                {"Parameter / Metrik": "Partition Coefficient (PC) & Modified PC", "Nilai": f"PC = {indeks_val['PC']:.4f} | MPC = {indeks_val['MPC']:.4f}"},
                {"Parameter / Metrik": "Partition Entropy (PE)", "Nilai": f"{indeks_val['PE']:.4f}"},
                {"Parameter / Metrik": "Xie-Beni Index (XB)", "Nilai": f"{indeks_val['XB']:.4f}"},
            ]
        )

        # Render visualisasi
        fig_peta = plot_peta_klaster(
            df_final,
            peta_sulawesi,
            hasil_lfgwc["klaster"],
            int(c_klaster),
            judul_peta=f"Peta Sebaran Klaster ({metode_analisis}, c={c_klaster}, IFV={indeks_val['IFV']:.4f})",
        )

        if is_hybrid:
            fig_konv = plot_konvergensi_fitnes(
                hasil_pso["riwayat_fitnes"],
                kolom_iter="Iterasi",
                kolom_fitnes="Fitnes_Gbest",
                judul_grafik=f"Grafik Konvergensi Nilai Fungsi Fitnes Global Best PSO-V (c={c_klaster}, delta={delta_val})",
            )
        else:
            fig_konv = plot_konvergensi_fitnes(
                hasil_lfgwc["riwayat_lfgwc"],
                kolom_iter="Iterasi",
                kolom_fitnes="Fitnes_V",
                judul_grafik=f"Grafik Konvergensi Nilai Fungsi Fitnes LFGWC Mandiri (c={c_klaster}, beta={beta_val})",
            )

        paket_hasil = {
            "metode": metode_analisis,
            "is_hybrid": is_hybrid,
            "is_populasi": is_populasi,
            "c": int(c_klaster),
            "klaster_aktif": klaster_aktif,
            "beta": float(beta_val),
            "d_thr_label": d_thr_label,
            "delta": float(delta_val) if is_hybrid else None,
            "waktu_total": waktu_total,
            "t_pso": hasil_pso["t_pso"] if is_hybrid else 0,
            "t_lfgwc": hasil_lfgwc["t_lfgwc"],
            "indeks_val": indeks_val,
            "pra": pra,
            "tabel_dthr": tabel_dthr,
            "rekap_parameter": rekap_parameter,
            "tabel_V0_z": tabel_V0_z,
            "tabel_V0_asli": tabel_V0_asli,
            "tabel_V_akhir_z": tabel_V_akhir_z,
            "tabel_V_akhir_asli": tabel_V_akhir_asli,
            "tabel_anggota": tabel_anggota,
            "tabel_ringkasan": tabel_ringkasan,
            "profil_klaster": profil_klaster,
            "fig_peta": fig_peta,
            "fig_konv": fig_konv,
        }
        st.session_state["hasil_terakhir"] = paket_hasil

        # Simpan ke riwayat perbandingan multi-skenario
        run_ke = len(st.session_state["riwayat_perbandingan"]) + 1
        st.session_state["riwayat_perbandingan"].append(
            {
                "Uji_Ke": run_ke,
                "Metode": "LFGWC-PSO-V" if is_hybrid else "LFGWC Saja",
                "c": int(c_klaster),
                "Klaster_Aktif": f"{klaster_aktif}/{c_klaster}",
                "beta": float(beta_val),
                "d_thr": d_thr_label,
                "delta": float(delta_val) if is_hybrid else np.nan,
                "Iter_PSO": hasil_pso["t_pso"] if is_hybrid else 0,
                "Iter_LFGWC": hasil_lfgwc["t_lfgwc"],
                "IFV": indeks_val["IFV"],
                "PC": indeks_val["PC"],
                "PE": indeks_val["PE"],
                "XB": indeks_val["XB"],
                "Waktu_Detik": round(waktu_total, 4),
            }
        )

        status_box.update(
            label=f"Analisis selesai dalam {waktu_total:.2f} detik | IFV = {indeks_val['IFV']:.4f}",
            state="complete",
            expanded=False,
        )

# ==============================================================================
# TAMPILAN OUTPUT TERSTRUKTUR (6 TAB AKADEMIS)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Pra-Pemrosesan & Uji Asumsi",
        "2. Peta & Profil Klaster",
        "3. Konvergensi Fitnes & Centroid",
        "4. Perbandingan Hasil Uji",
        "5. Unduh Paket Hasil",
        "6. Panduan & Glosarium",
    ]
)

if st.session_state["hasil_terakhir"] is None:
    with tab1:
        st.info("Data telah tervalidasi. Klik tombol **🚀 Jalankan Analisis Klaster** pada panel kiri untuk melihat seluruh keluaran.")
        st.dataframe(bulat4(df_final[["Provinsi", "Kab/Kota"] + kolom_x + ["Longitude", "Latitude"]]), use_container_width=True, hide_index=True)
    with tab6:
        st.markdown("### Petunjuk Penggunaan & Glosarium Sistem")
        st.download_button(
            "⬇️ Unduh Buku Panduan Pengguna (PDF)",
            data=buat_pdf_panduan_gui(),
            file_name="Panduan_Penggunaan_GUI_LFGWC_PSOV.pdf",
            mime="application/pdf",
        )
else:
    res = st.session_state["hasil_terakhir"]
    pra = res["pra"]
    iv = res["indeks_val"]

    # --------------------------------------------------------------------------
    # TAB 1: PRA-PEMROSESAN, Z-SCORE, UJI KMO (JIKA SAMPEL), & VIF
    # --------------------------------------------------------------------------
    with tab1:
        st.subheader("Data Terintegrasi, Statistik Deskriptif, & Uji Asumsi")
        st.dataframe(pra["tabel_deskriptif"], use_container_width=True, hide_index=True)

        col_uji1, col_uji2 = st.columns(2)
        with col_uji1:
            st.markdown("#### Pemeriksaan Non-Multikolinearitas (VIF)")
            st.dataframe(pra["tabel_vif"], use_container_width=True, hide_index=True)
            if pra["vif_terpenuhi"]:
                st.success("Seluruh variabel memenuhi asumsi non-multikolinearitas (VIF < 10).")
            else:
                st.warning("Terdapat variabel dengan VIF >= 10 (indikasi multikolinearitas).")

        with col_uji2:
            st.markdown("#### Uji Kecukupan Sampel (KMO & Bartlett)")
            if res["is_populasi"]:
                st.info(
                    "Mode **Data Populasi (Sensus)** aktif. Uji KMO dilewati karena observasi mencakup seluruh populasi target."
                )
            else:
                kmo = pra["kmo_result"]
                st.metric("Nilai KMO Keseluruhan", f"{kmo['kmo_overall']:.4f}", delta=kmo["kategori"])
                st.caption(
                    f"Bartlett's Test of Sphericity: Chi-Square = {kmo['chi_square']:.4f} "
                    f"(df = {kmo['df']}, p-value = {kmo['p_value']:.6f})"
                )
                st.dataframe(kmo["tabel_msa"], use_container_width=True, hide_index=True)

        with st.expander("Lihat Matriks Standardisasi Z-Score & Struktur Ketetanggaan d_thr"):
            st.markdown("**Hasil Standardisasi Z-Score**")
            st.dataframe(pra["tabel_zscore"], use_container_width=True, hide_index=True)
            st.markdown("**Evaluasi Struktur Ketetanggaan pada Berbagai Ambang Jarak (d_thr)**")
            st.dataframe(res["tabel_dthr"], use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # TAB 2: PETA KLASTER, RINGKASAN KARAKTERISTIK (PROFIL CEPAT), & ANGGOTA
    # --------------------------------------------------------------------------
    with tab2:
        # Kartu Metrik Utama
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Indeks Validitas (IFV)</div>'
                f'<div class="metric-value">{iv["IFV"]:.4f}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Klaster Aktif</div>'
                f'<div class="metric-value">{res["klaster_aktif"]} / {res["c"]}</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            iter_teks = f"PSO: {res['t_pso']} | LFGWC: {res['t_lfgwc']}" if res["is_hybrid"] else f"LFGWC: {res['t_lfgwc']}"
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Iterasi Konvergensi</div>'
                f'<div class="metric-value" style="font-size:1.2rem;">{iter_teks}</div></div>',
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Waktu Komputasi</div>'
                f'<div class="metric-value">{res["waktu_total"]:.2f} dtk</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        col_peta, col_profil = st.columns([1.15, 1.0])

        with col_peta:
            st.subheader("Peta Sebaran Klaster Pulau Sulawesi")
            st.pyplot(res["fig_peta"], use_container_width=True)

        with col_profil:
            st.subheader("Ringkasan Karakteristik Tiap Klaster (Profil Cepat)")
            for prof in res["profil_klaster"]:
                st.markdown(
                    f"""
                    <div class="cluster-card" style="border-left: 5px solid {prof['warna']};">
                        <div style="font-weight:700; font-size:1.02rem; color:#0F294A;">
                            <span class="swatch-box" style="background:{prof['warna']};"></span>
                            Klaster {prof['klaster']} — {prof['jumlah_anggota']} Wilayah ({prof['persentase']:.2f}%)
                        </div>
                        <div style="font-size:0.86rem; margin-top:0.4rem;">
                            <b>Karakteristik Tinggi (Z ≥ +0,50):</b> {', '.join(prof['dominan_tinggi'])}<br>
                            <b>Karakteristik Rendah (Z ≤ -0,50):</b> {', '.join(prof['dominan_rendah'])}
                        </div>
                        <div style="font-size:0.82rem; color:#475569; margin-top:0.45rem;">
                            <b>Anggota:</b> {', '.join(prof['daftar_wilayah']) if prof['daftar_wilayah'] else '-'}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.subheader("Tabel Derajat Keanggotaan Akhir & Penetapan Klaster Wilayah")
        st.dataframe(res["tabel_anggota"], use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # TAB 3: GRAFIK KONVERGENSI FUNGSI FITNES & TABEL CENTROID (PSO -> LFGWC)
    # --------------------------------------------------------------------------
    with tab3:
        st.subheader("Grafik Konvergensi Nilai Fungsi Fitnes")
        st.caption(
            "Grafik menampilkan perkembangan nilai fungsi fitnes f(z) = 1 / J_LFGWC pada setiap iterasi hingga mencapai titik konvergen."
        )
        st.pyplot(res["fig_konv"], use_container_width=True)

        st.markdown("---")
        st.subheader("1. Pusat Klaster Awal V^(0) (Hasil Optimasi PSO-V)" if res["is_hybrid"] else "1. Pusat Klaster Awal V^(0) (Inisialisasi LFGWC)")
        tab_v0_z, tab_v0_asli = st.tabs(["Skala Z-Score", "Skala Asli Variabel"])
        with tab_v0_z:
            st.dataframe(res["tabel_V0_z"], use_container_width=True, hide_index=True)
        with tab_v0_asli:
            st.dataframe(res["tabel_V0_asli"], use_container_width=True, hide_index=True)

        st.subheader("2. Pusat Klaster Akhir V (Hasil Konvergensi LFGWC)")
        tab_vf_z, tab_vf_asli = st.tabs(["Skala Z-Score", "Skala Asli Variabel"])
        with tab_vf_z:
            st.dataframe(res["tabel_V_akhir_z"], use_container_width=True, hide_index=True)
        with tab_vf_asli:
            st.dataframe(res["tabel_V_akhir_asli"], use_container_width=True, hide_index=True)

        st.subheader("3. Rekapitulasi Parameter, Waktu Komputasi, & Seluruh Indeks Validitas")
        st.dataframe(res["rekap_parameter"], use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # TAB 4: PERBANDINGAN BEBERAPA HASIL UJI (MULTI-SCENARIO)
    # --------------------------------------------------------------------------
    with tab4:
        st.subheader("Perbandingan Hasil Antar Skenario Eksekusi")
        st.caption(
            "Setiap kali Anda mengubah parameter (misalnya jumlah klaster c, bobot beta, d_thr, atau membandingkan LFGWC Saja vs LFGWC-PSO-V) "
            "dan menekan tombol jalankan, hasilnya otomatis tercatat di tabel perbandingan ini."
        )
        df_komparasi = bulat4(pd.DataFrame(st.session_state["riwayat_perbandingan"]))
        st.dataframe(df_komparasi, use_container_width=True, hide_index=True)

        if len(df_komparasi) >= 2:
            st.bar_chart(
                df_komparasi.set_index("Uji_Ke")["IFV"],
                use_container_width=True,
            )

        if st.button("🗑️ Bersihkan Riwayat Perbandingan"):
            st.session_state["riwayat_perbandingan"] = []
            st.rerun()

    # --------------------------------------------------------------------------
    # TAB 5: UNDUHAN PAKET HASIL LENGKAP
    # --------------------------------------------------------------------------
    with tab5:
        st.subheader("Unduhan Paket Hasil Penelitian (Excel, CSV, Peta PNG, & Panduan PDF)")
        st.write(
            "Seluruh tabel hasil uji, matriks pusat klaster awal & akhir, matriks derajat keanggotaan, "
            "serta rekap parameter dan indeks validitas telah dikemas dalam satu berkas multi-sheet siap salin ke laporan."
        )

        # Siapkan paket Excel multi-sheet
        sheets_ekspor = {
            "1_Rekap_Param_Validitas": res["rekap_parameter"],
            "2_Ringkasan_Klaster": res["tabel_ringkasan"],
            "3_Hasil_Klaster_Anggota": res["tabel_anggota"],
            "4_Centroid_Akhir_Asli": res["tabel_V_akhir_asli"],
            "5_Centroid_Akhir_ZScore": res["tabel_V_akhir_z"],
            "6_Centroid_Awal_V0_ZScore": res["tabel_V0_z"],
            "7_Centroid_Awal_V0_Asli": res["tabel_V0_asli"],
            "8_Stat_Deskriptif": pra["tabel_deskriptif"],
            "9_Uji_VIF": pra["tabel_vif"],
            "10_Struktur_d_thr": res["tabel_dthr"],
            "11_Data_ZScore": pra["tabel_zscore"],
        }
        if not res["is_populasi"] and pra["kmo_result"] is not None:
            sheets_ekspor["12_Uji_KMO_MSA"] = pra["kmo_result"]["tabel_msa"]
        if st.session_state["riwayat_perbandingan"]:
            sheets_ekspor["13_Perbandingan_Skenario"] = bulat4(pd.DataFrame(st.session_state["riwayat_perbandingan"]))

        excel_bytes = ekspor_paket_excel(sheets_ekspor)

        import io
        buf_png = io.BytesIO()
        res["fig_peta"].savefig(buf_png, format="png", dpi=300, bbox_inches="tight")

        buf_konv_png = io.BytesIO()
        res["fig_konv"].savefig(buf_konv_png, format="png", dpi=300, bbox_inches="tight")

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "📊 Unduh Paket Lengkap Hasil Uji (.xlsx Multi-Sheet)",
                data=excel_bytes,
                file_name=f"Paket_Hasil_LFGWC_c{res['c']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                type="primary",
            )
            st.download_button(
                "📋 Unduh Rekap Parameter & Indeks Validitas (.csv)",
                data=res["rekap_parameter"].to_csv(index=False).encode("utf-8"),
                file_name=f"Rekap_Parameter_Validitas_c{res['c']}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                "📑 Unduh Tabel Hasil Klaster Wilayah (.csv)",
                data=res["tabel_anggota"].to_csv(index=False).encode("utf-8"),
                file_name=f"Hasil_Klaster_Sulawesi_c{res['c']}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with col_dl2:
            st.download_button(
                "🗺️ Unduh Peta Klaster Pulau Sulawesi (PNG 300 DPI)",
                data=buf_png.getvalue(),
                file_name=f"Peta_Klaster_Sulawesi_c{res['c']}.png",
                mime="image/png",
                use_container_width=True,
            )
            st.download_button(
                "📈 Unduh Grafik Konvergensi Fitnes (PNG 300 DPI)",
                data=buf_konv_png.getvalue(),
                file_name=f"Konvergensi_Fitnes_c{res['c']}.png",
                mime="image/png",
                use_container_width=True,
            )
            st.download_button(
                "📘 Unduh PDF Petunjuk Penggunaan & Glosarium",
                data=buat_pdf_panduan_gui(),
                file_name="Petunjuk_Penggunaan_GUI_LFGWC_PSOV.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    # --------------------------------------------------------------------------
    # TAB 6: PANDUAN PENGGUNAAN & GLOSARIUM DI DALAM GUI
    # --------------------------------------------------------------------------
    with tab6:
        st.subheader("Panduan Penggunaan Aplikasi & Glosarium Akademis")
        st.download_button(
            "⬇️ Unduh Versi Cetak PDF Petunjuk Penggunaan",
            data=buat_pdf_panduan_gui(),
            file_name="Petunjuk_Penggunaan_GUI_LFGWC_PSOV.pdf",
            mime="application/pdf",
            type="primary",
        )

        st.markdown(
            """
            #### Alur Penggunaan Sistem
            1. **Pemilihan Sumber Data:** Pilih *Data Default Skripsi*, masukkan tautan Google Spreadsheet publik (*Siapa saja yang memiliki link - Pelihat*), atau unggah berkas `.xlsx`/`.csv` dengan kolom wajib `Provinsi`, `Kab/Kota`, serta minimal 2 variabel numerik.
            2. **Validasi Pra-Eksekusi:** Sistem memeriksa kecocokan nama wilayah dengan batas administrasi 81 Kabupaten/Kota Pulau Sulawesi, *missing value*, dan varians nol.
            3. **Konfigurasi Parameter:** Tentukan cakupan data (*Populasi* vs *Sampel*), pilih metode (*LFGWC-PSO-V* atau *LFGWC Saja*), atur parameter pada formulir, lalu klik **Jalankan Analisis Klaster**.
            4. **Evaluasi & Komparasi:** Tinjau peta tematik, ringkasan karakteristik tiap klaster, grafik konvergensi fungsi fitnes $f(z)$, matriks pusat awal $V^{(0)}$ dan akhir $V$, serta bandingkan beberapa skenario uji pada tab **Perbandingan Hasil Uji**.

            ---
            #### Glosarium Parameter & Indeks Validitas
            | Istilah / Simbol | Penjelasan Akademis |
            | :--- | :--- |
            | **LFGWC** | *Local Fuzzy Geographically Weighted Clustering*; metode klasterisasi fuzzy yang memasukkan pembobotan spasial lokal berdasarkan ketetanggaan jarak. |
            | **PSO-V** | *Particle Swarm Optimization* pada ruang pusat klaster $V$; algoritma metaheuristik untuk mencari posisi centroid awal optimal $V^{(0)}$ sebelum iterasi LFGWC. |
            | **$m$ (Fuzzifier)** | Eksponen pembobot derajat keanggotaan fuzzy ($m > 1$, standar $m = 2$). |
            | **$\\beta$ & $\\alpha$** | Bobot pengaruh spasial ($0 \\le \\beta \\le 1$) dan bobot non-spasial ($\\alpha = 1 - \\beta$). |
            | **$d_{\\text{thr}}$** | Ambang batas jarak lokal (km) penentu ketetanggaan antarwilayah. Nilai **Optimal** dihitung dari jarak terjauh antar-tetangga terdekat pertama ($\max_i \min_{j \\neq i} d_{ij}$). |
            | **$N_{\\text{pop}}$ & $\\delta$** | Ukuran populasi partikel PSO dan koefisien pengali batas kecepatan maksimum partikel ($\\gamma_{\\max}$). |
            | **Fungsi Fitnes $f(z)$** | Kebalikan dari fungsi objektif LFGWC ($f(z) = 1 / J_{\\text{LFGWC}}$); grafik naik menandakan peningkatan kualitas solusi. |
            | **IFV** | *Index of Fuzzy Validity*; kriteria validitas utama yang menggabungkan separasi maksimum antar-centroid ($SD_{\\max}$) dan kerapatan intra-klaster ($\\sigma_D$). Nilai IFV terbesar menunjukkan jumlah klaster optimal. |
            | **PC, MPC, PE, XB** | *Partition Coefficient*, *Modified PC*, *Partition Entropy*, dan *Xie-Beni Index* sebagai metrik pembanding kekompakan dan pemisahan klaster. |
            | **Uji KMO & VIF** | *Kaiser-Meyer-Olkin* menguji kecukupan sampel ($\\ge 0{,}50$ layak); *Variance Inflation Factor* mendeteksi multikolinearitas ($\\text{VIF} < 10$ terpenuhi). |
            """
        )
