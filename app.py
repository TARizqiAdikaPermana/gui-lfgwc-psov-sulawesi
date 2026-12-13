import io
import itertools
import re
import time
import numpy as np
import pandas as pd
import streamlit as st

from core_lfgwc import (
    DEFAULT_SHEET_ID,
    DEFAULT_SHEET_NAME,
    PULAU_PROVINSI_INDONESIA,
    bangun_W_dstd,
    bangun_matriks_spasial,
    baca_tabel_fleksibel,
    buat_profil_klaster,
    bulat4,
    dapatkan_palet_klaster,
    ekspor_paket_excel,
    ekspor_paket_zip,
    ekstrak_url_gsheet,
    hitung_pra_pemrosesan,
    hitung_semua_indeks_validitas,
    jalankan_lfgwc,
    jalankan_psov,
    muat_data_spasial_indonesia,
    parse_input_skenario,
    plot_konvergensi_fitnes,
    plot_peta_klaster,
    validasi_dan_integrasi_data,
)

st.set_page_config(
    page_title="Analisis LFGWC-PSO-V",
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
if "paket_multi_skenario" not in st.session_state:
    st.session_state["paket_multi_skenario"] = {}


@st.cache_data(show_spinner=False)
def get_peta_indonesia_cached():
    return muat_data_spasial_indonesia()


@st.cache_data(show_spinner=False)
def get_template_excel_bytes():
    df_tpl = pd.DataFrame(
        {
            "Provinsi": ["Nama_Provinsi", "Sulawesi Selatan", "Jawa Tengah"],
            "Kab/Kota": ["Nama_Kab/Kota_1", "Kota Makassar", "Kota Surakarta"],
            "V1": ["Nilai_Variabel_1", "85,66", "83.45"],
            "V2": ["Nilai_Variabel_2", "105.770,00", "48120.50"],
            "Vp": ["Nilai_Variabel_p", "4,43", "7.85"],
        }
    )
    return ekspor_paket_excel({"Template_Format_Data": df_tpl})


st.markdown(
    """
    <div class="header-banner">
        <h1 style="margin:0 0 0.35rem 0; font-size:1.85rem;">
            Analisis LFGWC-PSO-V
        </h1>
        <div style="font-size:0.93rem; color:#475569;">
            <i>Local Fuzzy Geographically Weighted Clustering</i> dengan Optimasi Pusat Klaster <i>Particle Swarm Optimization</i> (PSO-V)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("Memuat peta referensi administrasi Kabupaten/Kota..."):
    peta_referensi, _ = get_peta_indonesia_cached()

with st.sidebar:
    st.markdown("## Tahapan Analisis")
    st.markdown("### 1. Sumber Data Variabel")
    st.caption("Silakan pilih sumber data. Opsi yang tersedia yaitu:")
    sumber_opsi = st.radio(
        "Sumber data:",
        [
            "Muat Data Default (Skripsi)",
            "Muat Tautan Google Spreadsheet",
            "Unggah file Excel/CSV",
        ],
        index=0,
        label_visibility="collapsed",
    )

    if sumber_opsi == "Muat Data Default (Skripsi)":
        st.caption("Berupa data yang digunakan dalam analisis skripsi.")
        if st.button("Muat Data Default (Skripsi)", width="stretch", type="primary"):
            try:
                url_def = ekstrak_url_gsheet(DEFAULT_SHEET_ID, DEFAULT_SHEET_NAME)
                df_loaded = baca_tabel_fleksibel(url_def, nama_sheet=DEFAULT_SHEET_NAME, tipe_file="csv")
                st.session_state["df_input_aktif"] = df_loaded
                st.session_state["sumber_data_label"] = "Data Default (Skripsi)"
                st.session_state["koreksi_nama_manual"] = {}
                st.success("Data default skripsi berhasil dimuat.")
            except Exception as e:
                st.error(f"Gagal memuat Google Spreadsheet default: {e}")

    elif sumber_opsi == "Muat Tautan Google Spreadsheet":
        st.caption("Silakan masukkan tautan Google Spreadsheet. Pastikan akses tautan dapat diakses oleh siapa saja.")
        link_gsheet = st.text_input(
            "Tempel tautan Google Spreadsheet:",
            placeholder="https://docs.google.com/spreadsheets/d/...",
        )
        nama_sheet_in = st.text_input(
            "Nama Sheet (apabila terdiri dari beberapa sheets):",
            value="",
            placeholder="Kosongkan untuk mengakses sheet pertama",
        )
        if st.button("Ambil Data dari Tautan", width="stretch", type="primary"):
            if not link_gsheet.strip():
                st.warning("Masukkan tautan Google Spreadsheet terlebih dahulu.")
            else:
                try:
                    url_csv = ekstrak_url_gsheet(link_gsheet, nama_sheet_in.strip())
                    df_loaded = baca_tabel_fleksibel(
                        url_csv, nama_sheet=nama_sheet_in.strip(), tipe_file="csv"
                    )
                    st.session_state["df_input_aktif"] = df_loaded
                    st.session_state["sumber_data_label"] = "Google Spreadsheet Eksternal"
                    st.session_state["koreksi_nama_manual"] = {}
                    st.success("Data dari Google Spreadsheet berhasil dimuat.")
                except Exception as e:
                    st.error(f"Gagal membaca Google Spreadsheet: {e}")

    else:
        st.caption("Silakan unggah file Excel (.xlsx) atau CSV (.csv) Anda.")
        nama_sheet_excel = st.text_input(
            "Nama Sheet (apabila terdiri dari beberapa sheets):",
            value="",
            placeholder="Kosongkan untuk mengakses sheet pertama",
        )
        file_up = st.file_uploader("Unggah file (.xlsx atau .csv):", type=["xlsx", "csv"])
        st.caption("Pastikan semua struktur data sesuai dengan format atau template berikut:")
        st.download_button(
            "Unduh Template Format Data (.xlsx)",
            data=get_template_excel_bytes(),
            file_name="Template_Format_LFGWC_PSOV.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        if file_up is not None:
            try:
                df_loaded = baca_tabel_fleksibel(
                    file_up, nama_sheet=nama_sheet_excel.strip(), tipe_file=file_up.name
                )
                st.session_state["df_input_aktif"] = df_loaded
                st.session_state["sumber_data_label"] = f"File Unggahan ({file_up.name})"
                st.session_state["koreksi_nama_manual"] = {}
                st.success(f"File '{file_up.name}' berhasil dimuat.")
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")

    st.divider()

    st.markdown("### 2. Pemilihan Skenario Parameter")
    st.caption(
        "Sistem menyediakan baik untuk satu kali skenario parameter maupun berbagai skenario parameter."
    )
    with st.form("form_parameter_analisis"):
        filter_wilayah = st.selectbox(
            "Cakupan Wilayah Referensi:",
            [
                "Seluruh Indonesia / Bebas Pulau",
                "Pilih Pulau Tertentu",
            ],
            index=0,
        )
        pulau_pilihan = st.multiselect(
            "Pilih Pulau (jika memilih 'Pilih Pulau Tertentu'):",
            options=list(PULAU_PROVINSI_INDONESIA.keys()),
            default=["Sulawesi"],
        )

        jenis_data = st.radio(
            "Cakupan Observasi:",
            ["Data Populasi (Sensus)", "Data Sampel (Aktifkan Uji KMO)"],
            index=0,
        )
        hitung_kmo_paksa = st.checkbox(
            "Tetap tampilkan Uji KMO meski mode Data Populasi",
            value=False,
        )

        st.info(
            "Untuk satu kali skenario parameter, cukup masukkan satu nilai parameter. "
            "Apabila digunakan berbagai skenario parameter, gunakan kurung. Gunakan pemisah titik koma (;) "
            "untuk pemisah parameter dan pemisah koma (,) atau titik (.) untuk pemisah desimal. "
            "Contoh: `(2;3;4,5)` berarti menggunakan tiga skenario untuk parameter 2 lalu 3 dan terakhir 4,5. "
            "Anda bisa mengombinasikan berbagai skenario seluruh parameter yang ada. "
            "Perhatikan rentang nilai parameter yang dibolehkan. Semakin kompleks skenario parameter yang dicoba, "
            "semakin lama waktu komputasi yang dibutuhkan."
        )

        st.markdown("**Parameter Spasial & LFGWC**")
        c_input = st.text_input("Jumlah Klaster (2 s.d. n-1):", value="7")
        m_input = st.text_input("Pembobot Fuzzy (m > 1):", value="2")
        beta_input = st.text_input("Bobot Spasial (beta, rentang [0, 1]):", value="0,25")

        mode_dthr = st.selectbox(
            "Ambang Batas Jarak (d_thr):",
            [
                "Optimal",
                "Input Manual (km)",
            ],
            index=0,
        )
        dthr_manual_input = st.text_input(
            "Nilai d_thr Manual (km, > 0; diisi jika memilih Input Manual):",
            value="100",
        )

        eps_input = st.text_input(
            "Toleransi Konvergensi LFGWC (epsilon > 0, contoh: 1e-6 atau 0,000001):",
            value="1e-6",
        )
        max_iter_lfgwc_input = st.text_input(
            "Maksimum Iterasi LFGWC (bilangan bulat >= 1):",
            value="10000",
        )

        st.markdown("**Parameter Optimasi PSO-V**")
        n_pop_input = st.text_input("Jumlah Partikel (N_pop >= 1):", value="1000")
        delta_input = st.text_input("Koefisien Kecepatan Maks (delta, rentang (0, 1]):", value="0,25")
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            omega_0_input = st.text_input("Inersia Awal (w0 > 0):", value="0,9")
            phi_1_input = st.text_input("Kognitif (phi_1 > 0):", value="2")
        with col_w2:
            omega_max_input = st.text_input("Inersia Akhir (w_max > 0):", value="0,4")
            phi_2_input = st.text_input("Sosial (phi_2 > 0):", value="2")

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            max_iter_pso_input = st.text_input("Maksimum Iterasi PSO (>= 1):", value="10000")
        with col_p2:
            max_stagnan_pso_input = st.text_input("Batas Stagnan (>= 1):", value="100")

        random_seed_input = st.text_input(
            "Random Seed (bilangan bulat >= 0):",
            value="24050123130059",
        )
        tombol_eksekusi = st.form_submit_button("Jalankan Analisis LFGWC-PSO-V", width="stretch", type="primary")

if filter_wilayah == "Pilih Pulau Tertentu":
    prov_terpilih = []
    for p_nama in pulau_pilihan:
        prov_terpilih.extend(PULAU_PROVINSI_INDONESIA.get(p_nama, []))
    peta_aktif = (
        peta_referensi[peta_referensi["WADMPR"].str.upper().isin(prov_terpilih)].copy()
        if prov_terpilih
        else peta_referensi.copy()
    )
else:
    peta_aktif = peta_referensi.copy()

tab_petunjuk, tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Petunjuk Penggunaan",
        "1. Pra-Pemrosesan & Uji Asumsi",
        "2. Peta & Profil Klaster",
        "3. Konvergensi Fitnes & Centroid",
        "4. Perbandingan Hasil Uji",
        "5. Unduh Paket Hasil",
    ]
)

with tab_petunjuk:
    st.subheader("Petunjuk Penggunaan")
    st.markdown(
        """
Analisis ini mendukung dataset baik link google spreadsheet maupun dari file xlsx/csv yang bisa Anda inputkan. Pastikan formatnya mengikuti format berikut:
        """
    )
    df_format_panduan = pd.DataFrame(
        [
            {
                "Provinsi": "Nama_Provinsi",
                "Kab/Kota": "Nama_Kab/Kota_1",
                "V1": "Nilai_Variabel_1",
                "Vj": "...",
                "Vp": "Nilai_Variabel_p",
            },
            {
                "Provinsi": "...",
                "Kab/Kota": "...",
                "V1": "...",
                "Vj": "...",
                "Vp": "...",
            },
            {
                "Provinsi": "Nama_Provinsi",
                "Kab/Kota": "Nama_Kab/Kota_n",
                "V1": "Nilai_Variabel_1",
                "Vj": "...",
                "Vp": "Nilai_Variabel_p",
            },
        ]
    )
    st.dataframe(df_format_panduan, width="stretch", hide_index=True)
    st.markdown(
        r"""
Kolom yang harus ada (kolom wajib) yaitu `Provinsi`, `Kab/Kota` dan variabel berpola `V1`, `V2`, ..., `Vp` ($j = 1, 2, \dots, p$). Anda boleh menyertakan kolom tambahan apa pun karena sistem hanya mengakses kolom wajib tersebut. Sistem mendukung pemisah titik maupun koma. Sistem mendukung berapapun dan dimanapun Kabupaten/Kota di Indonesia.

Untuk memulai analisis, perhatikan panel sebelah kiri (**Tahapan Analisis**).
        """
    )

if st.session_state["df_input_aktif"] is None:
    with tab1:
        st.info(
            "Silakan pilih sumber data pada panel sebelah kiri (Tahapan Analisis -> Sumber Data Variabel) "
            "untuk memulai validasi dan analisis."
        )
    st.stop()

df_raw_aktif = st.session_state["df_input_aktif"]
hasil_validasi = validasi_dan_integrasi_data(
    df_raw_aktif,
    peta_aktif,
    koreksi_manual=st.session_state["koreksi_nama_manual"],
)

with st.container():
    col_info1, col_info2, col_info3 = st.columns([2, 1, 1.5])
    col_info1.markdown(f"**Sumber Data Aktif:** `{st.session_state['sumber_data_label']}`")
    col_info2.markdown(f"**Baris Input:** `{len(df_raw_aktif)} baris`")
    var_teks = ", ".join(hasil_validasi["kolom_v_asli"]) if hasil_validasi["kolom_v_asli"] else "-"
    col_info3.markdown(f"**Variabel Terdeteksi ($p={len(hasil_validasi['kolom_variabel'])}$):** `{var_teks}`")

    if not hasil_validasi["tabel_penyeragaman"].empty:
        with st.expander("Penyeragaman Nama Kabupaten/Kota", expanded=False):
            st.dataframe(hasil_validasi["tabel_penyeragaman"], width="stretch", hide_index=True)

    for warn_msg in hasil_validasi["warnings"]:
        st.warning(f"Peringatan Data: {warn_msg}")

    if not hasil_validasi["valid"]:
        for err_msg in hasil_validasi["errors"]:
            st.error(f"Validasi Gagal: {err_msg}")

        if not hasil_validasi["tabel_mismatch"].empty:
            st.markdown("#### Perbaikan Nama Wilayah yang Tidak Cocok")
            st.dataframe(hasil_validasi["tabel_mismatch"], width="stretch", hide_index=True)
            if st.button("Terapkan Saran Pencocokan Nama Otomatis"):
                tambahan_map = {}
                for _, row_m in hasil_validasi["tabel_mismatch"].iterrows():
                    saran = row_m["Saran_Nama_Resmi_Peta"]
                    if saran and not saran.startswith("("):
                        tambahan_map[row_m["Kab_Kota_Input"]] = saran
                st.session_state["koreksi_nama_manual"].update(tambahan_map)
                st.rerun()

        if not hasil_validasi["info_missing"].empty:
            st.markdown("#### Rincian Baris/Kolom dengan Nilai Kosong atau Gagal Dikonversi")
            st.dataframe(hasil_validasi["info_missing"], width="stretch", hide_index=True)

        st.stop()

df_final = hasil_validasi["df_final"]
kolom_x = hasil_validasi["kolom_variabel"]
n_wilayah = len(df_final)
p_variabel = len(kolom_x)

if n_wilayah <= p_variabel:
    st.error(
        f"Dimensi Tidak Memenuhi: Jumlah wilayah (n = {n_wilayah}) harus lebih besar dari jumlah variabel (p = {p_variabel})."
    )
    st.stop()

if tombol_eksekusi:
    daftar_error_param = []

    list_c, err = parse_input_skenario(c_input, "Jumlah Klaster (c)", tipe="int", min_val=2, max_val=n_wilayah - 1)
    if err:
        daftar_error_param.append(err)

    list_m, err = parse_input_skenario(m_input, "Pembobot Fuzzy (m)", tipe="float", min_val=1.0, inklusi_min=False)
    if err:
        daftar_error_param.append(err)

    list_beta, err = parse_input_skenario(beta_input, "Bobot Spasial (beta)", tipe="float", min_val=0.0, max_val=1.0)
    if err:
        daftar_error_param.append(err)

    if mode_dthr == "Input Manual (km)":
        list_dthr_val, err = parse_input_skenario(
            dthr_manual_input, "Nilai d_thr Manual (km)", tipe="float", min_val=0.0, inklusi_min=False
        )
        if err:
            daftar_error_param.append(err)
    else:
        list_dthr_val = [None]

    list_eps, err = parse_input_skenario(
        eps_input, "Toleransi Konvergensi LFGWC (epsilon)", tipe="float", min_val=0.0, inklusi_min=False
    )
    if err:
        daftar_error_param.append(err)

    list_max_lfgwc, err = parse_input_skenario(
        max_iter_lfgwc_input, "Maksimum Iterasi LFGWC", tipe="int", min_val=1
    )
    if err:
        daftar_error_param.append(err)

    list_npop, err = parse_input_skenario(n_pop_input, "Jumlah Partikel (N_pop)", tipe="int", min_val=1)
    if err:
        daftar_error_param.append(err)

    list_delta, err = parse_input_skenario(
        delta_input, "Koefisien Kecepatan Maks (delta)", tipe="float", min_val=0.0, max_val=1.0, inklusi_min=False
    )
    if err:
        daftar_error_param.append(err)

    list_w0, err = parse_input_skenario(omega_0_input, "Inersia Awal (w0)", tipe="float", min_val=0.0, inklusi_min=False)
    if err:
        daftar_error_param.append(err)

    list_wmax, err = parse_input_skenario(
        omega_max_input, "Inersia Akhir (w_max)", tipe="float", min_val=0.0, inklusi_min=False
    )
    if err:
        daftar_error_param.append(err)

    list_phi1, err = parse_input_skenario(phi_1_input, "Kognitif (phi_1)", tipe="float", min_val=0.0, inklusi_min=False)
    if err:
        daftar_error_param.append(err)

    list_phi2, err = parse_input_skenario(phi_2_input, "Sosial (phi_2)", tipe="float", min_val=0.0, inklusi_min=False)
    if err:
        daftar_error_param.append(err)

    list_max_pso, err = parse_input_skenario(max_iter_pso_input, "Maksimum Iterasi PSO", tipe="int", min_val=1)
    if err:
        daftar_error_param.append(err)

    list_stagnan, err = parse_input_skenario(max_stagnan_pso_input, "Batas Stagnan", tipe="int", min_val=1)
    if err:
        daftar_error_param.append(err)

    list_seed, err = parse_input_skenario(random_seed_input, "Random Seed", tipe="int", min_val=0)
    if err:
        daftar_error_param.append(err)

    if daftar_error_param:
        for e_msg in daftar_error_param:
            st.error(f"Parameter Ditolak: {e_msg}")
    else:
        kombinasi_skenario = list(
            itertools.product(
                list_c,
                list_m,
                list_beta,
                list_dthr_val,
                list_eps,
                list_max_lfgwc,
                list_npop,
                list_delta,
                list_w0,
                list_wmax,
                list_phi1,
                list_phi2,
                list_max_pso,
                list_stagnan,
                list_seed,
            )
        )
        total_skenario = len(kombinasi_skenario)
        is_populasi = jenis_data == "Data Populasi (Sensus)"

        with st.status(
            f"Menjalankan {total_skenario} skenario LFGWC-PSO-V secara berurutan...", expanded=True
        ) as status_box:
            pra = hitung_pra_pemrosesan(
                df_final, kolom_x, is_populasi=is_populasi, paksa_kmo=hitung_kmo_paksa
            )
            X_std = pra["X_std"]
            dist_spasial, d_thr_opt, tabel_dthr = bangun_matriks_spasial(df_final)

            prog_skenario = st.progress(0.0, text=f"Menyiapkan {total_skenario} skenario...")
            cache_pso_berantai = {}

            for idx_sk, comb in enumerate(kombinasi_skenario, start=1):
                (
                    c_val,
                    m_val,
                    beta_val,
                    dthr_val_in,
                    eps_val,
                    max_lfgwc_val,
                    npop_val,
                    delta_val,
                    w0_val,
                    wmax_val,
                    phi1_val,
                    phi2_val,
                    max_pso_val,
                    stagnan_val,
                    seed_val,
                ) = comb

                t_mulai_sk = time.time()
                run_ke = len(st.session_state["riwayat_perbandingan"]) + 1
                label_skenario = f"Skenario {run_ke} (c={c_val}, beta={beta_val}, delta={delta_val})"
                prog_skenario.progress(
                    (idx_sk - 1) / total_skenario,
                    text=f"Mengeksekusi {idx_sk}/{total_skenario}: {label_skenario}...",
                )

                if dthr_val_in is None:
                    d_thr_dipakai = d_thr_opt
                    d_thr_label = f"Optimal ({d_thr_opt:.4f} km)"
                else:
                    d_thr_dipakai = float(dthr_val_in)
                    d_thr_label = f"{d_thr_dipakai:.2f} km (Manual)"

                W_dstd = bangun_W_dstd(dist_spasial, d_thr_dipakai)

                # Tahap 1: PSO-V Global mencari pusat klaster awal optimal V^(0)
                t0_pso = time.time()
                kunci_grup_pso = (
                    float(m_val),
                    int(npop_val),
                    float(w0_val),
                    float(wmax_val),
                    float(phi1_val),
                    float(phi2_val),
                    float(delta_val),
                    int(max_pso_val),
                    float(eps_val),
                    int(stagnan_val),
                    int(seed_val),
                )
                if kunci_grup_pso not in cache_pso_berantai:
                    cache_pso_berantai[kunci_grup_pso] = {
                        "rng": np.random.default_rng(int(seed_val)),
                        "hasil_per_c": {},
                    }
                grup_pso = cache_pso_berantai[kunci_grup_pso]
                c_maks_cache = max(grup_pso["hasil_per_c"].keys(), default=1)
                for c_step in range(c_maks_cache + 1, int(c_val) + 1):
                    grup_pso["hasil_per_c"][c_step] = jalankan_psov(
                        X=X_std,
                        c=c_step,
                        m=float(m_val),
                        N_pop=int(npop_val),
                        omega_0=float(w0_val),
                        omega_max=float(wmax_val),
                        phi_1=float(phi1_val),
                        phi_2=float(phi2_val),
                        delta_val=float(delta_val),
                        MaxIter_PSO=int(max_pso_val),
                        epsilon_PSO=float(eps_val),
                        MaxStagnant_PSO=int(stagnan_val),
                        random_seed=int(seed_val),
                        rng=grup_pso["rng"],
                    )
                hasil_pso = grup_pso["hasil_per_c"][int(c_val)]
                t_pso_detik = time.time() - t0_pso
                # Tahap 2: LFGWC Spasial dimulai dari V^(0) hasil PSO-V
                t0_lfgwc = time.time()
                hasil_lfgwc = jalankan_lfgwc(
                    X=X_std,
                    W_dstd=W_dstd,
                    c=int(c_val),
                    beta_val=float(beta_val),
                    m=float(m_val),
                    epsilon_LFGWC=float(eps_val),
                    MaxIter_LFGWC=int(max_lfgwc_val),
                    V0=hasil_pso["V0"],
                    random_seed=int(seed_val),
                )
                t_lfgwc_detik = time.time() - t0_lfgwc
                waktu_total = time.time() - t_mulai_sk

                indeks_val = hitung_semua_indeks_validitas(
                    X_std, hasil_lfgwc["U"], hasil_lfgwc["V"], m=float(m_val)
                )

                palet_hasil = dapatkan_palet_klaster(int(c_val))
                nama_klaster = [f"Klaster {k}" for k in range(1, int(c_val) + 1)]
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

                df_anggota = pd.DataFrame(
                    {
                        "Provinsi": df_final["Provinsi"],
                        "Kab/Kota": df_final["Kab/Kota"],
                        "Klaster": hasil_lfgwc["klaster"],
                        "Max_Derajat_Keanggotaan": hasil_lfgwc["max_u"],
                    }
                )
                for k in range(int(c_val)):
                    df_anggota[f"mu''_K{k+1}"] = hasil_lfgwc["U"][:, k]
                tabel_anggota = bulat4(df_anggota)

                tabel_ringkasan = bulat4(
                    df_anggota.groupby("Klaster", as_index=False).agg(
                        Jumlah_Anggota=("Kab/Kota", "count"),
                        Persentase_Wilayah=("Kab/Kota", lambda s: len(s) / n_wilayah * 100.0),
                    )
                )

                profil_klaster = buat_profil_klaster(
                    df_anggota, V_akhir_z, V_akhir_asli, kolom_x, palet_warna=palet_hasil
                )
                klaster_aktif = int(df_anggota["Klaster"].nunique())

                rekap_parameter = pd.DataFrame(
                    [
                        {"Parameter / Metrik": "Label Skenario", "Nilai": label_skenario},
                        {"Parameter / Metrik": "Metode Analisis", "Nilai": "LFGWC-PSO-V (Tahap 1 PSO-V -> Tahap 2 LFGWC)"},
                        {"Parameter / Metrik": "Cakupan Data", "Nilai": f"{jenis_data} (n = {n_wilayah}, p = {p_variabel})"},
                        {"Parameter / Metrik": "Jumlah Klaster (c)", "Nilai": f"{c_val} (Aktif: {klaster_aktif}/{c_val})"},
                        {"Parameter / Metrik": "Pembobot Fuzzy (m)", "Nilai": f"{m_val}"},
                        {"Parameter / Metrik": "Bobot Spasial (beta) / Non-Spasial (alpha)", "Nilai": f"beta = {beta_val} | alpha = {1.0 - beta_val:.4f}"},
                        {"Parameter / Metrik": "Ambang Batas Jarak (d_thr)", "Nilai": d_thr_label},
                        {"Parameter / Metrik": "Parameter PSO-V", "Nilai": f"N_pop={npop_val}, delta={delta_val}, w=[{w0_val}->{wmax_val}], phi1={phi1_val}, phi2={phi2_val}, seed={seed_val}"},
                        {"Parameter / Metrik": "Iterasi Konvergensi PSO-V", "Nilai": str(hasil_pso["t_pso"])},
                        {"Parameter / Metrik": "Iterasi Konvergensi LFGWC", "Nilai": str(hasil_lfgwc["t_lfgwc"])},
                        {"Parameter / Metrik": "Fitnes Awal -> Fitnes Akhir (PSO-V)", "Nilai": f"{hasil_pso['gbest_fit_awal']:.6f} -> {hasil_pso['gbest_fit_akhir']:.6f}"},
                        {"Parameter / Metrik": "Waktu Komputasi Total (detik)", "Nilai": f"{waktu_total:.4f} dtk (PSO-V: {t_pso_detik:.4f} dtk | LFGWC: {t_lfgwc_detik:.4f} dtk)"},
                        {"Parameter / Metrik": "IFV (Index of Fuzzy Validity) [Utama]", "Nilai": f"{indeks_val['IFV']:.4f}"},
                        {"Parameter / Metrik": "SD_max / Sigma_D", "Nilai": f"{indeks_val['SD_max']:.4f} / {indeks_val['Sigma_D']:.4f}"},
                        {"Parameter / Metrik": "Partition Coefficient (PC) & Modified PC", "Nilai": f"PC = {indeks_val['PC']:.4f} | MPC = {indeks_val['MPC']:.4f}"},
                        {"Parameter / Metrik": "Partition Entropy (PE)", "Nilai": f"{indeks_val['PE']:.4f}"},
                        {"Parameter / Metrik": "Xie-Beni Index (XB)", "Nilai": f"{indeks_val['XB']:.4f}"},
                    ]
                )

                fig_peta = plot_peta_klaster(
                    df_final,
                    peta_aktif,
                    hasil_lfgwc["klaster"],
                    int(c_val),
                    judul_peta=f"{label_skenario} — LFGWC-PSO-V (n={n_wilayah}, c={c_val}, IFV={indeks_val['IFV']:.4f})",
                )

                fig_konv = plot_konvergensi_fitnes(
                    hasil_pso["riwayat_fitnes"],
                    kolom_iter="Iterasi",
                    kolom_fitnes="Fitnes_Gbest",
                    judul_grafik=f"Konvergensi Fitnes Global Best PSO-V ({label_skenario}, c={c_val}, delta={delta_val})",
                )

                paket_hasil = {
                    "label_skenario": label_skenario,
                    "n_wilayah": n_wilayah,
                    "c": int(c_val),
                    "klaster_aktif": klaster_aktif,
                    "waktu_total": waktu_total,
                    "t_pso": hasil_pso["t_pso"],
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

                kunci_skenario = f"Uji_{run_ke}_c{c_val}"
                st.session_state["paket_multi_skenario"][kunci_skenario] = {
                    "klaster": tabel_anggota,
                    "rekap": rekap_parameter,
                    "centroid": tabel_V_akhir_asli,
                }
                st.session_state["riwayat_perbandingan"].append(
                    {
                        "Uji_Ke": run_ke,
                        "Skenario": label_skenario,
                        "Wilayah_n": n_wilayah,
                        "c": int(c_val),
                        "Klaster_Aktif": f"{klaster_aktif}/{c_val}",
                        "m": float(m_val),
                        "beta": float(beta_val),
                        "d_thr": d_thr_label,
                        "N_pop": int(npop_val),
                        "delta": float(delta_val),
                        "Iter_PSO": hasil_pso["t_pso"],
                        "Iter_LFGWC": hasil_lfgwc["t_lfgwc"],
                        "IFV": indeks_val["IFV"],
                        "PC": indeks_val["PC"],
                        "MPC": indeks_val["MPC"],
                        "PE": indeks_val["PE"],
                        "XB": indeks_val["XB"],
                        "Waktu_Detik": round(waktu_total, 4),
                    }
                )

            prog_skenario.progress(1.0, text=f"Seluruh {total_skenario} skenario selesai dijalankan.")
            status_box.update(
                label=f"{total_skenario} skenario selesai | Hasil terakhir IFV = {st.session_state['hasil_terakhir']['indeks_val']['IFV']:.4f}",
                state="complete",
                expanded=False,
            )

if st.session_state["hasil_terakhir"] is None:
    with tab1:
        st.info("Data telah tervalidasi. Atur skenario parameter di panel kiri lalu klik **Jalankan Analisis LFGWC-PSO-V**.")
        st.dataframe(
            bulat4(df_final[["Provinsi", "Kab/Kota"] + kolom_x + ["Longitude", "Latitude"]]),
            width="stretch",
            hide_index=True,
        )
else:
    res = st.session_state["hasil_terakhir"]
    pra = res["pra"]
    iv = res["indeks_val"]

    with tab1:
        st.subheader(
            f"Statistik Deskriptif Variabel Terpilih ({', '.join(hasil_validasi['kolom_v_asli'])} -> {', '.join(kolom_x)})"
        )
        st.dataframe(pra["tabel_deskriptif"], width="stretch", hide_index=True)

        col_uji1, col_uji2 = st.columns(2)
        with col_uji1:
            st.markdown("#### Pemeriksaan Non-Multikolinearitas (VIF)")
            st.dataframe(pra["tabel_vif"], width="stretch", hide_index=True)
            if pra["vif_terpenuhi"]:
                st.success("Seluruh variabel memenuhi asumsi non-multikolinearitas (VIF < 10).")
            else:
                st.warning("Terdapat variabel dengan VIF >= 10 (indikasi multikolinearitas).")

        with col_uji2:
            st.markdown("#### Uji Kecukupan Sampel (KMO & Bartlett)")
            if pra["kmo_result"] is None:
                st.info("Mode Data Populasi (Sensus) aktif dan opsi KMO paksa tidak dicentang. Uji KMO dilewati.")
            else:
                kmo = pra["kmo_result"]
                st.metric("Nilai KMO Keseluruhan", f"{kmo['kmo_overall']:.4f}", delta=kmo["kategori"])
                st.caption(
                    f"Bartlett's Test: Chi-Square = {kmo['chi_square']:.4f} "
                    f"(df = {kmo['df']}, p-value = {kmo['p_value']:.6f})"
                )
                st.dataframe(kmo["tabel_msa"], width="stretch", hide_index=True)

        with st.expander("Lihat Matriks Standardisasi Z-Score & Struktur Ketetanggaan d_thr"):
            st.dataframe(pra["tabel_zscore"], width="stretch", hide_index=True)
            st.dataframe(res["tabel_dthr"], width="stretch", hide_index=True)

    with tab2:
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
            iter_teks = f"PSO-V: {res['t_pso']} | LFGWC: {res['t_lfgwc']}"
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

        palet_aktif_preview = dapatkan_palet_klaster(res["c"])
        swatches_html = "".join(
            f'<span style="display:inline-block; margin:8px 10px 4px 0; font-size:0.82rem;">'
            f'<span class="swatch-box" style="background:{palet_aktif_preview[i]};"></span>Klaster {i+1}</span>'
            for i in range(res["c"])
        )
        st.markdown(f"**Palet Warna Klaster Aktif ({res['c']} Klaster):** {swatches_html}", unsafe_allow_html=True)

        st.markdown("---")
        col_peta, col_profil = st.columns([1.15, 1.0])

        with col_peta:
            st.subheader("Peta Sebaran Klaster")
            st.pyplot(res["fig_peta"], width="stretch")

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
                            <b>Karakteristik Tinggi (Z >= +0,50):</b> {', '.join(prof['dominan_tinggi'])}<br>
                            <b>Karakteristik Rendah (Z <= -0,50):</b> {', '.join(prof['dominan_rendah'])}
                        </div>
                        <div style="font-size:0.82rem; color:#475569; margin-top:0.45rem;">
                            <b>Anggota:</b> {', '.join(prof['daftar_wilayah']) if prof['daftar_wilayah'] else '-'}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.subheader("Tabel Derajat Keanggotaan Akhir & Penetapan Klaster Wilayah")
        st.dataframe(res["tabel_anggota"], width="stretch", hide_index=True)

    with tab3:
        st.subheader("Grafik Konvergensi Nilai Fungsi Fitnes (PSO-V)")
        st.pyplot(res["fig_konv"], width="stretch")

        st.markdown("---")
        st.subheader("1. Pusat Klaster Awal V^(0) (Hasil Optimasi PSO-V)")
        tab_v0_z, tab_v0_asli = st.tabs(["Skala Z-Score", "Skala Asli Variabel"])
        with tab_v0_z:
            st.dataframe(res["tabel_V0_z"], width="stretch", hide_index=True)
        with tab_v0_asli:
            st.dataframe(res["tabel_V0_asli"], width="stretch", hide_index=True)

        st.subheader("2. Pusat Klaster Akhir V (Hasil Konvergensi LFGWC)")
        tab_vf_z, tab_vf_asli = st.tabs(["Skala Z-Score", "Skala Asli Variabel"])
        with tab_vf_z:
            st.dataframe(res["tabel_V_akhir_z"], width="stretch", hide_index=True)
        with tab_vf_asli:
            st.dataframe(res["tabel_V_akhir_asli"], width="stretch", hide_index=True)

        st.subheader("3. Rekapitulasi Parameter, Waktu Komputasi, & Seluruh Indeks Validitas")
        st.dataframe(res["rekap_parameter"], width="stretch", hide_index=True)

    with tab4:
        st.subheader("Perbandingan Hasil Antar Skenario Eksekusi")
        if st.session_state["riwayat_perbandingan"]:
            df_komparasi = bulat4(pd.DataFrame(st.session_state["riwayat_perbandingan"]))
            st.dataframe(df_komparasi, width="stretch", hide_index=True)

            if len(df_komparasi) >= 2:
                st.bar_chart(df_komparasi.set_index("Uji_Ke")["IFV"], width="stretch")

            if st.button("Bersihkan Riwayat Perbandingan"):
                st.session_state["riwayat_perbandingan"] = []
                st.session_state["paket_multi_skenario"] = {}
                st.rerun()
        else:
            st.info("Belum ada riwayat skenario tersimpan.")

    with tab5:
        st.subheader("Unduhan Paket Hasil Analisis")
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
        if pra["kmo_result"] is not None:
            sheets_ekspor["12_Uji_KMO_MSA"] = pra["kmo_result"]["tabel_msa"]
        if st.session_state["riwayat_perbandingan"]:
            sheets_ekspor["13_Perbandingan_Skenario"] = bulat4(
                pd.DataFrame(st.session_state["riwayat_perbandingan"])
            )

        for idx_sk, (_, dict_sk) in enumerate(list(st.session_state["paket_multi_skenario"].items())[-5:], start=1):
            sheets_ekspor[f"Sk{idx_sk}_Klaster"] = dict_sk["klaster"]

        excel_bytes = ekspor_paket_excel(sheets_ekspor)
        csv_rekap_bytes = res["rekap_parameter"].to_csv(index=False).encode("utf-8")
        csv_klaster_bytes = res["tabel_anggota"].to_csv(index=False).encode("utf-8")

        buf_png = io.BytesIO()
        res["fig_peta"].savefig(buf_png, format="png", dpi=300, bbox_inches="tight")
        peta_png_bytes = buf_png.getvalue()

        buf_konv_png = io.BytesIO()
        res["fig_konv"].savefig(buf_konv_png, format="png", dpi=300, bbox_inches="tight")
        konv_png_bytes = buf_konv_png.getvalue()

        berkas_zip = {
            f"Paket_Hasil_LFGWC_PSOV_c{res['c']}.xlsx": excel_bytes,
            f"Rekap_Parameter_Validitas_c{res['c']}.csv": csv_rekap_bytes,
            f"Hasil_Klaster_n{res['n_wilayah']}_c{res['c']}.csv": csv_klaster_bytes,
            f"Peta_Klaster_n{res['n_wilayah']}_c{res['c']}.png": peta_png_bytes,
            f"Konvergensi_Fitnes_PSOV_c{res['c']}.png": konv_png_bytes,
        }
        if st.session_state["riwayat_perbandingan"]:
            berkas_zip["Perbandingan_Semua_Skenario.csv"] = (
                bulat4(pd.DataFrame(st.session_state["riwayat_perbandingan"]))
                .to_csv(index=False)
                .encode("utf-8")
            )
        zip_bytes = ekspor_paket_zip(berkas_zip)

        st.download_button(
            "Unduh Seluruh Paket Hasil Analisis Sekaligus (.zip)",
            data=zip_bytes,
            file_name=f"Paket_Lengkap_LFGWC_PSOV_n{res['n_wilayah']}_c{res['c']}.zip",
            mime="application/zip",
            width="stretch",
            type="primary",
        )

        st.markdown("---")
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "Unduh Paket Lengkap Hasil Uji (.xlsx Multi-Sheet)",
                data=excel_bytes,
                file_name=f"Paket_Hasil_LFGWC_PSOV_c{res['c']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
            st.download_button(
                "Unduh Rekap Parameter & Indeks Validitas (.csv)",
                data=csv_rekap_bytes,
                file_name=f"Rekap_Parameter_Validitas_c{res['c']}.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Unduh Tabel Hasil Klaster Wilayah (.csv)",
                data=csv_klaster_bytes,
                file_name=f"Hasil_Klaster_n{res['n_wilayah']}_c{res['c']}.csv",
                mime="text/csv",
                width="stretch",
            )

        with col_dl2:
            st.download_button(
                "Unduh Peta Klaster (PNG 300 DPI)",
                data=peta_png_bytes,
                file_name=f"Peta_Klaster_n{res['n_wilayah']}_c{res['c']}.png",
                mime="image/png",
                width="stretch",
            )
            st.download_button(
                "Unduh Grafik Konvergensi Fitnes PSO-V (PNG 300 DPI)",
                data=konv_png_bytes,
                file_name=f"Konvergensi_Fitnes_PSOV_c{res['c']}.png",
                mime="image/png",
                width="stretch",
            )
