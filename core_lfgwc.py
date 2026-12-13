import io
import os
import re
import time
import difflib
from urllib.parse import quote

import gdown
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF
from scipy.spatial.distance import cdist
from scipy.stats import chi2

# ==============================================================================
# KONSTANTA & PALET WARNA AKADEMIS (COLORBLIND-SAFE)
# ==============================================================================
PROVINSI_SULAWESI = [
    "SULAWESI UTARA",
    "SULAWESI TENGAH",
    "SULAWESI SELATAN",
    "SULAWESI TENGGARA",
    "GORONTALO",
    "SULAWESI BARAT",
]

MAPPING_KAB_DEFAULT = {
    "Kepulauan Siau Tagulandang Biaro": "Kep. Siau Tagulandang Biaro",
    "Kota Baubau": "Kota Bau Bau",
    "Palu": "Kota Palu",
    "Tojo Una-Una": "Tojo Una Una",
    "Tolitoli": "Toli-Toli",
}

DEFAULT_SHEET_ID = "1Y6fuxmx3ev_sD16y0nJhIyzQpWlGhfZAaQzF0V1j1uw"
DEFAULT_SHEET_NAME = "Sulawesi"
DEFAULT_GDB_ID = "1Swu_qcJl_i8CtltIv6a-f3sQqbF2ze7S"

# Palet warna semantik akademis (selaras dengan Gambar 12 skripsi + ekstensi hingga 12 klaster)
PALET_KLASTER = [
    "#08306B",  # Klaster 1: Biru Tua (Maju / Perkotaan Utama)
    "#FDAE61",  # Klaster 2: Oranye Lembut (Agraris / Menengah Bawah)
    "#762A83",  # Klaster 3: Ungu Akademis (Industri / Karakteristik Khusus)
    "#41AB5D",  # Klaster 4: Hijau Zamrud (Berkembang Menengah Atas)
    "#D73027",  # Klaster 5: Merah Bata (Capaian Rendah / Prioritas)
    "#FEE08B",  # Klaster 6: Kuning Emas (Transisi Menengah Bawah)
    "#2171B5",  # Klaster 7: Biru Menengah (Perkotaan & Penyangga)
    "#1B7837",  # Klaster 8: Hijau Tua
    "#E08214",  # Klaster 9: Jingga Tua
    "#542788",  # Klaster 10: Ungu Gelap
    "#6BAED6",  # Klaster 11: Biru Langit
    "#A63603",  # Klaster 12: Cokelat Terakota
]


# ==============================================================================
# 1. FUNGSI UTILITAS PEMFORMATAN & PARSING ANGKA
# ==============================================================================
def ke_float(val):
    """Mengubah teks angka format Indonesia ('1.234,56') atau standar menjadi float."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    teks = str(val).strip()
    if teks == "" or teks.lower() in {"nan", "null", "none", "-", "n/a"}:
        return np.nan
    # Jika mengandung koma dan titik (misal 1.234,56), hapus titik ribuan lalu ganti koma
    if "," in teks and "." in teks:
        if teks.rfind(",") > teks.rfind("."):
            teks = teks.replace(".", "").replace(",", ".")
        else:
            teks = teks.replace(",", "")
    elif "," in teks:
        teks = teks.replace(",", ".")
    try:
        return float(teks)
    except ValueError:
        return np.nan


def bulat4(df: pd.DataFrame) -> pd.DataFrame:
    """Membulatkan seluruh kolom bertipe float menjadi 4 angka di belakang koma."""
    out = df.copy()
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(4)
    return out


def ekstrak_url_gsheet(url_atau_id: str, nama_sheet_default: str = "Sulawesi") -> str:
    """Mengonversi URL Google Spreadsheet publik (viewer) menjadi tautan ekspor CSV."""
    teks = url_atau_id.strip()
    match_id = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", teks)
    sheet_id = match_id.group(1) if match_id else teks

    match_gid = re.search(r"[#&?]gid=([0-9]+)", teks)
    if match_gid:
        gid = match_gid.group(1)
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&gid={gid}"
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={quote(nama_sheet_default)}"


# ==============================================================================
# 2. PERSIAPAN DATA SPASIAL BIG (PULAU SULAWESI - 81 KAB/KOTA)
# ==============================================================================
def muat_data_spasial_sulawesi(
    path_geojson_lokal: str = "data/sulawesi_81_clean.geojson",
    gdb_drive_id: str = DEFAULT_GDB_ID,
) -> tuple[gpd.GeoDataFrame, dict]:
    """
    Memuat peta bersih 81 Kabupaten/Kota di Pulau Sulawesi.
    Prioritas 1: File GeoJSON lokal di repositori (instan).
    Prioritas 2: Unduh otomatis dari Google Drive BIG & pembersihan geometri.
    """
    if os.path.exists(path_geojson_lokal):
        peta_final = gpd.read_file(path_geojson_lokal)
        info_spasial = {
            "sumber": "Cache GeoJSON Lokal Repositori",
            "total_wilayah": len(peta_final),
            "jumlah_provinsi": peta_final["WADMPR"].nunique(),
        }
        return peta_final, info_spasial

    os.makedirs("data", exist_ok=True)
    path_zip = os.path.join("data", "BATASWILAYAH_KABKOTA.gdb.zip")
    if not os.path.exists(path_zip):
        gdown.download(id=gdb_drive_id, output=path_zip, quiet=True)

    peta_gdb = gpd.read_file(f"/vsizip/{path_zip}", layer="BATAS_KABKOTA_AR")
    peta_gdb.geometry = peta_gdb.geometry.force_2d()

    peta_raw = peta_gdb[
        peta_gdb["WADMPR"].str.strip().str.upper().isin(PROVINSI_SULAWESI)
    ].copy().reset_index(drop=True)
    del peta_gdb

    peta_raw["Luas_Geometri_km2"] = peta_raw.to_crs(epsg=6933).geometry.area / 1e6
    mask_kosong = peta_raw["WADMKK"].isna() | (peta_raw["WADMKK"].astype(str).str.strip() == "")
    peta_bernama = peta_raw[~mask_kosong].copy()

    peta_final = peta_bernama.dissolve(by=["WADMKK", "WADMPR"], as_index=False)
    luas_agg = peta_bernama.groupby(["WADMKK", "WADMPR"], as_index=False)["LUASWH"].sum()
    peta_final = peta_final.drop(columns=["LUASWH"]).merge(
        luas_agg, on=["WADMKK", "WADMPR"], how="left"
    )

    peta_final["Luas_Geometri_km2"] = peta_final.to_crs(epsg=6933).geometry.area / 1e6
    peta_final["Selisih_km2"] = np.abs(peta_final["LUASWH"] - peta_final["Luas_Geometri_km2"])
    peta_final["Selisih_%"] = (peta_final["Selisih_km2"] / peta_final["Luas_Geometri_km2"]) * 100.0
    peta_final["ID_Poligon"] = np.arange(1, len(peta_final) + 1)

    titik_rep = peta_final.geometry.representative_point()
    peta_final["Longitude"] = titik_rep.x
    peta_final["Latitude"] = titik_rep.y

    # Simpan GeoJSON bersih agar pemanggilan berikutnya instan
    try:
        peta_final.to_file(path_geojson_lokal, driver="GeoJSON")
    except Exception:
        pass

    info_spasial = {
        "sumber": "Database Spasial BIG (Google Drive)",
        "total_wilayah": len(peta_final),
        "jumlah_provinsi": peta_final["WADMPR"].nunique(),
    }
    return peta_final, info_spasial


# ==============================================================================
# 3. VALIDASI INPUT & INTEGRASI DATA TABULAR + SPASIAL
# ==============================================================================
def validasi_dan_integrasi_data(
    df_raw: pd.DataFrame,
    peta_final: gpd.GeoDataFrame,
    koreksi_manual: dict | None = None,
) -> dict:
    """
    Memvalidasi format tabel, kecocokan nama Kab/Kota Sulawesi, missing values,
    dan varians nol sebelum analisis dijalankan.
    """
    hasil_val = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "df_final": None,
        "kolom_variabel": [],
        "tabel_mismatch": pd.DataFrame(),
        "tabel_penyeragaman": pd.DataFrame(),
        "info_missing": pd.DataFrame(),
        "var_nol": [],
    }

    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # 1. Cek kolom wajib Provinsi dan Kab/Kota
    kol_prov = next((c for c in df.columns if c.lower() in {"provinsi", "wadmpr"}), None)
    kol_kab = next(
        (c for c in df.columns if c.lower() in {"kab/kota", "kabupaten/kota", "kabupaten_kota", "wadmkk"}),
        None,
    )

    if kol_prov is None or kol_kab is None:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            "Kolom wajib 'Provinsi' dan 'Kab/Kota' tidak ditemukan. Pastikan header tabel sesuai template."
        )
        return hasil_val

    df = df.rename(columns={kol_prov: "Provinsi", kol_kab: "Kab/Kota"})
    df["Provinsi"] = df["Provinsi"].astype(str).str.strip()
    df["Kab/Kota"] = df["Kab/Kota"].astype(str).str.strip()

    # 2. Identifikasi kolom variabel numerik (mengecualikan kolom Luas BPS jika ada)
    kolom_abaikan = {"provinsi", "kab/kota", "id_poligon", "longitude", "latitude"}
    kandidat_var = [
        c for c in df.columns
        if c.lower() not in kolom_abaikan and "luas" not in c.lower()
    ]

    if len(kandidat_var) < 2:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Minimal diperlukan 2 variabel numerik untuk klasterisasi multivariat (terdeteksi: {len(kandidat_var)})."
        )
        return hasil_val

    # Konversi seluruh kandidat variabel menggunakan parser angka Indonesia
    for col in kandidat_var:
        df[col] = df[col].apply(ke_float)

    # Buang kolom yang 100% NaN (misal kolom catatan teks)
    kolom_var_valid = [c for c in kandidat_var if not df[c].isna().all()]
    hasil_val["kolom_variabel"] = kolom_var_valid

    if len(kolom_var_valid) < 2:
        hasil_val["valid"] = False
        hasil_val["errors"].append("Kurang dari 2 kolom variabel numerik valid yang dapat dibaca.")
        return hasil_val

    # Cek kolom Luas BPS (opsional)
    kol_luas = next((c for c in df.columns if "luas" in c.lower()), None)
    if kol_luas:
        df["Luas_BPS_km2"] = df[kol_luas].apply(ke_float)

    # 3. Cek wilayah di luar 6 Provinsi Pulau Sulawesi
    mask_luar = ~df["Provinsi"].str.upper().isin(PROVINSI_SULAWESI)
    if mask_luar.any():
        wilayah_luar = df.loc[mask_luar, ["Provinsi", "Kab/Kota"]]
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Ditemukan {len(wilayah_luar)} baris di luar 6 Provinsi Pulau Sulawesi "
            f"({', '.join(wilayah_luar['Provinsi'].unique())}). Aplikasi ini dibatasi khusus untuk Pulau Sulawesi."
        )
        return hasil_val

    # 4. Penyeragaman otomatis nama Kabupaten/Kota + koreksi manual dari user
    gabungan_mapping = {**MAPPING_KAB_DEFAULT}
    if koreksi_manual:
        gabungan_mapping.update(koreksi_manual)

    log_seragam = []
    nama_baru_list = []
    for _, row in df.iterrows():
        asli = row["Kab/Kota"]
        # Normalisasi awalan umum seperti "Kab. " atau "Kabupaten "
        bersih = re.sub(r"^(Kab\.|Kabupaten)\s+", "", asli, flags=re.IGNORECASE).strip()
        # Cek case-insensitive pada mapping
        mapped = next(
            (v for k, v in gabungan_mapping.items() if k.lower() == bersih.lower() or k.lower() == asli.lower()),
            bersih,
        )
        if mapped != asli:
            log_seragam.append({"Provinsi": row["Provinsi"], "Nama_Input": asli, "Diseragamkan_Menjadi": mapped})
        nama_baru_list.append(mapped)

    df["Kab/Kota"] = nama_baru_list
    if log_seragam:
        hasil_val["tabel_penyeragaman"] = pd.DataFrame(log_seragam).drop_duplicates()

    # 5. Cek duplikasi Kab/Kota pada input
    dup_input = df[df.duplicated(subset=["Provinsi", "Kab/Kota"], keep=False)]
    if not dup_input.empty:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Terdapat duplikasi nama Kabupaten/Kota dalam data input: {', '.join(dup_input['Kab/Kota'].unique())}."
        )
        return hasil_val

    # 6. Pencocokan plek ketiplek dengan Peta Spasial 81 Kab/Kota Sulawesi
    df_spasial = peta_final.drop(columns=["geometry"]).rename(
        columns={"WADMKK": "Kabupaten_Kota", "WADMPR": "Provinsi_Peta", "LUASWH": "Luas_BIG_km2"}
    )
    df["Key_Kab"] = df["Kab/Kota"].str.strip().str.upper()
    df["Key_Prov"] = df["Provinsi"].str.strip().str.upper()
    df_spasial["Key_Kab"] = df_spasial["Kabupaten_Kota"].str.strip().str.upper()
    df_spasial["Key_Prov"] = df_spasial["Provinsi_Peta"].str.strip().str.upper()

    cek = df.merge(
        df_spasial[["Key_Kab", "Key_Prov"]],
        on=["Key_Kab", "Key_Prov"],
        how="left",
        indicator=True,
    )
    mismatch = cek[cek["_merge"] == "left_only"]

    if not mismatch.empty:
        daftar_resmi = df_spasial["Kabupaten_Kota"].tolist()
        baris_saran = []
        for _, r in mismatch.iterrows():
            kandidat = difflib.get_close_matches(r["Kab/Kota"], daftar_resmi, n=1, cutoff=0.45)
            prov_resmi = ""
            if kandidat:
                prov_resmi = df_spasial.loc[
                    df_spasial["Kabupaten_Kota"] == kandidat[0], "Provinsi_Peta"
                ].values[0]
            baris_saran.append(
                {
                    "Provinsi_Input": r["Provinsi"],
                    "Kab_Kota_Input": r["Kab/Kota"],
                    "Saran_Nama_Resmi_Peta": kandidat[0] if kandidat else "(Tidak ditemukan kemiripan)",
                    "Provinsi_Resmi": prov_resmi,
                }
            )
        hasil_val["tabel_mismatch"] = pd.DataFrame(baris_saran)
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Terdapat {len(mismatch)} nama Kabupaten/Kota yang belum cocok plek ketiplek dengan peta GeoJSON Sulawesi. "
            "Perbaiki pada tabel koreksi nama di bawah sebelum melanjutkan."
        )
        return hasil_val

    # 7. Gabungkan data tabular & koordinat representatif
    kol_spasial_ambil = [
        "Key_Kab", "Key_Prov", "ID_Poligon", "Luas_BIG_km2",
        "Luas_Geometri_km2", "Longitude", "Latitude"
    ]
    df_final = (
        df.merge(df_spasial[kol_spasial_ambil], on=["Key_Kab", "Key_Prov"], how="inner")
        .drop(columns=["Key_Kab", "Key_Prov"])
        .reset_index(drop=True)
    )

    # 8. Deteksi Missing Value pada variabel
    mask_na = df_final[kolom_var_valid].isna().any(axis=1)
    if mask_na.any():
        hasil_val["info_missing"] = df_final.loc[mask_na, ["Provinsi", "Kab/Kota"] + kolom_var_valid]
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Ditemukan nilai kosong (missing value / non-numerik) pada {mask_na.sum()} wilayah. "
            "Lengkapi data terlebih dahulu agar perhitungan Z-Score dan jarak tidak menghasilkan NaN."
        )
        return hasil_val

    # 9. Deteksi Varians Nol (konstan) pada variabel
    var_nol = [c for c in kolom_var_valid if np.std(df_final[c].values, ddof=0) == 0]
    if var_nol:
        hasil_val["var_nol"] = var_nol
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Variabel berikut memiliki varians nol (seluruh nilainya sama): {', '.join(var_nol)}. "
            "Variabel konstan akan menyebabkan pembagian nol saat standardisasi Z-Score."
        )
        return hasil_val

    # 10. Peringatan jumlah wilayah sampel vs populasi
    if len(df_final) < 81:
        hasil_val["warnings"].append(
            f"Dataset memuat {len(df_final)} dari 81 Kab/Kota di Pulau Sulawesi (mode Data Sampel disarankan "
            "untuk mengaktifkan uji kecukupan sampel KMO)."
        )

    hasil_val["df_final"] = df_final
    return hasil_val


# ==============================================================================
# 4. STATISTIK DESKRIPTIF, Z-SCORE, UJI KMO & BARTLETT, SERTA VIF
# ==============================================================================
def hitung_pra_pemrosesan(
    df_final: pd.DataFrame,
    kolom_x: list[str],
    is_populasi: bool = True,
) -> dict:
    """Menghitung statistik deskriptif, Z-Score, uji KMO (jika sampel), dan VIF."""
    X_raw = df_final[kolom_x].values.astype(float)
    n, p = X_raw.shape
    ddof = 0 if is_populasi else 1

    tabel_desk = bulat4(
        pd.DataFrame(
            {
                "Variabel": kolom_x,
                "Rata-rata": np.mean(X_raw, axis=0),
                "Median": np.median(X_raw, axis=0),
                "Minimum": np.min(X_raw, axis=0),
                "Maksimum": np.max(X_raw, axis=0),
                "Variansi": np.var(X_raw, axis=0, ddof=ddof),
                "Standar Deviasi": np.std(X_raw, axis=0, ddof=ddof),
            }
        )
    )

    mu_vec = np.mean(X_raw, axis=0).reshape(p, 1)
    sigma_vec = np.std(X_raw, axis=0, ddof=ddof).reshape(p, 1)
    X_std = (X_raw - mu_vec.T) / sigma_vec.T

    df_zscore = pd.DataFrame(X_std, columns=[f"x*_{j+1} ({kolom_x[j]})" for j in range(p)])
    df_zscore.insert(0, "Kab/Kota", df_final["Kab/Kota"].values)
    df_zscore.insert(0, "Provinsi", df_final["Provinsi"].values)
    tabel_zscore = bulat4(df_zscore)

    # Uji KMO & Bartlett's Test (wajib dievaluasi bila bukan data populasi)
    kmo_result = None
    if not is_populasi:
        R = np.corrcoef(X_std, rowvar=False)
        P_inv = np.linalg.pinv(R)
        diag_p = np.sqrt(np.maximum(np.diag(P_inv), 1e-15))
        A_partial = -P_inv / np.outer(diag_p, diag_p)
        np.fill_diagonal(A_partial, 0.0)

        R_no_diag = R.copy()
        np.fill_diagonal(R_no_diag, 0.0)

        r2_sum = np.sum(R_no_diag ** 2)
        a2_sum = np.sum(A_partial ** 2)
        kmo_overall = float(r2_sum / (r2_sum + a2_sum)) if (r2_sum + a2_sum) > 0 else 0.0

        msa_per_var = []
        for j in range(p):
            r2_j = np.sum(R_no_diag[:, j] ** 2)
            a2_j = np.sum(A_partial[:, j] ** 2)
            msa_per_var.append(float(r2_j / (r2_j + a2_j)) if (r2_j + a2_j) > 0 else 0.0)

        det_R = max(float(np.linalg.det(R)), 1e-300)
        chi_sq = -(n - 1.0 - (2.0 * p + 5.0) / 6.0) * np.log(det_R)
        df_bartlett = int(p * (p - 1) / 2)
        p_val_bartlett = float(1.0 - chi2.cdf(chi_sq, df_bartlett))

        if kmo_overall >= 0.80:
            kategori_kmo = "Sangat Baik (Meritorious / Marvelous >= 0,80)"
        elif kmo_overall >= 0.70:
            kategori_kmo = "Baik (Middling: 0,70 - 0,79)"
        elif kmo_overall >= 0.60:
            kategori_kmo = "Cukup (Mediocre: 0,60 - 0,69)"
        elif kmo_overall >= 0.50:
            kategori_kmo = "Batas Minimum Layak (Miserable: 0,50 - 0,59)"
        else:
            kategori_kmo = "Tidak Layak (< 0,50)"

        kmo_result = {
            "kmo_overall": round(kmo_overall, 4),
            "kategori": kategori_kmo,
            "layak": kmo_overall >= 0.50,
            "chi_square": round(float(chi_sq), 4),
            "df": df_bartlett,
            "p_value": round(p_val_bartlett, 6),
            "tabel_msa": bulat4(
                pd.DataFrame(
                    {
                        "Variabel": kolom_x,
                        "MSA_Individual": msa_per_var,
                        "Status": np.where(np.array(msa_per_var) >= 0.50, "Layak (>= 0,50)", "Rendah (< 0,50)"),
                    }
                )
            ),
        }

    # Uji Multikolinearitas (VIF)
    corr_matrix = np.corrcoef(X_std, rowvar=False)
    try:
        vif_values = np.diag(np.linalg.inv(corr_matrix))
    except np.linalg.LinAlgError:
        vif_values = np.diag(np.linalg.pinv(corr_matrix))

    tabel_vif = bulat4(
        pd.DataFrame(
            {
                "Variabel": kolom_x,
                "R_j^2": 1.0 - (1.0 / np.maximum(vif_values, 1e-12)),
                "VIF_j": vif_values,
                "Keterangan": np.where(vif_values < 10.0, "Memenuhi (VIF < 10)", "Multikolinearitas (VIF >= 10)"),
            }
        )
    )

    return {
        "X_raw": X_raw,
        "X_std": X_std,
        "mu_vec": mu_vec,
        "sigma_vec": sigma_vec,
        "tabel_deskriptif": tabel_desk,
        "tabel_zscore": tabel_zscore,
        "kmo_result": kmo_result,
        "tabel_vif": tabel_vif,
        "vif_terpenuhi": bool(np.all(vif_values < 10.0)),
    }


# ==============================================================================
# 5. MATRIKS SPASIAL, ALGORITMA PSO-V, LFGWC, DAN INDEKS VALIDITAS
# ==============================================================================
def bangun_matriks_spasial(df_final: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
    """Menghitung matriks jarak Euclidean (km), d_thr optimal, dan tabel struktur ketetanggaan."""
    n = len(df_final)
    coords_km = np.column_stack(
        (df_final["Longitude"].values * 111.32, df_final["Latitude"].values * 110.57)
    )
    dist_spasial = cdist(coords_km, coords_km, metric="euclidean")
    np.fill_diagonal(dist_spasial, np.inf)

    d_thr_optimal = float(np.max(np.min(dist_spasial, axis=1)))
    kandidat_d = [25, 50, 75, 100, 125, 150, "optimal"]

    baris_dthr = []
    for item in kandidat_d:
        is_opt = isinstance(item, str)
        d_val = d_thr_optimal if is_opt else float(item)
        lbl = f"Optimal ({d_thr_optimal:.4f} km)" if is_opt else f"{d_val:.0f} km"
        n_murni = np.sum(dist_spasial <= (d_val + 1e-5), axis=1)
        n_efektif = np.where(n_murni == 0, 1, n_murni)
        jml_iso = int(np.sum(n_murni == 0))
        baris_dthr.append(
            {
                "Ambang_Batas_Jarak": lbl,
                "Radius_km": d_val,
                "Wilayah_Terisolasi": jml_iso,
                "Terisolasi_%": (jml_iso / n) * 100.0,
                "Min_Tetangga": int(np.min(n_murni)),
                "Median": float(np.median(n_efektif)),
                "Rata_Rata": float(np.mean(n_efektif)),
                "Maksimum": int(np.max(n_efektif)),
            }
        )

    return dist_spasial, d_thr_optimal, bulat4(pd.DataFrame(baris_dthr))


def bangun_W_dstd(dist_spasial: np.ndarray, d_thr_val: float) -> np.ndarray:
    """Membangun matriks bobot spasial lokal terstandardisasi W^(d_std)."""
    n = dist_spasial.shape[0]
    nn1_idx = np.argmin(dist_spasial, axis=1)
    W_d = np.zeros((n, n), dtype=float)
    for i in range(n):
        tetangga = np.where(dist_spasial[i] <= (d_thr_val + 1e-5))[0]
        if len(tetangga) == 0:
            tetangga = np.array([nn1_idx[i]])
        W_d[i, tetangga] = 1.0 / (dist_spasial[i, tetangga] ** 2)
    return W_d / np.sum(W_d, axis=1, keepdims=True)


def hitung_U_nonspasial(X_data: np.ndarray, V_mat: np.ndarray, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung matriks derajat keanggotaan nonspasial U."""
    dist_XV = cdist(X_data, V_mat, metric="euclidean")
    if np.any(dist_XV == 0):
        U_out = np.zeros_like(dist_XV)
        for i in range(len(X_data)):
            nol = dist_XV[i] == 0
            if np.any(nol):
                U_out[i, nol] = 1.0 / np.sum(nol)
            else:
                rasio = (dist_XV[i, :, None] / dist_XV[i, None, :]) ** (2.0 / (m - 1.0))
                U_out[i] = 1.0 / np.sum(rasio, axis=1)
        return U_out, dist_XV
    rasio = (dist_XV[:, :, None] / dist_XV[:, None, :]) ** (2.0 / (m - 1.0))
    return 1.0 / np.sum(rasio, axis=2), dist_XV


def evaluasi_fitnes_psov(X: np.ndarray, Z_col: np.ndarray, c: int, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung fungsi objektif J_LFGWC(V; X) dan fungsi fitnes f(z_q) = 1 / J."""
    p = X.shape[1]
    V_all = Z_col.T.reshape(Z_col.shape[1], c, p)
    dist_sq = np.sum((X[None, :, None, :] - V_all[:, None, :, :]) ** 2, axis=-1)
    nol = dist_sq == 0
    if np.any(nol):
        inv_d = np.where(nol, 1.0, dist_sq) ** (-1.0 / (m - 1.0))
        U_non = inv_d / np.sum(inv_d, axis=2, keepdims=True)
        U_nol = nol / np.maximum(np.sum(nol, axis=2, keepdims=True), 1)
        U_non = np.where(np.any(nol, axis=2, keepdims=True), U_nol, U_non)
    else:
        inv_d = dist_sq ** (-1.0 / (m - 1.0))
        U_non = inv_d / np.sum(inv_d, axis=2, keepdims=True)
    J_vals = np.sum((U_non ** m) * dist_sq, axis=(1, 2))
    fit_vals = np.where(J_vals > 0, 1.0 / J_vals, 1e15)
    return J_vals, fit_vals


def jalankan_psov(
    X: np.ndarray,
    c: int,
    m: float = 2.0,
    N_pop: int = 1000,
    omega_0: float = 0.9,
    omega_max: float = 0.4,
    phi_1: float = 2.0,
    phi_2: float = 2.0,
    delta_val: float = 0.25,
    MaxIter_PSO: int = 10000,
    epsilon_PSO: float = 1e-6,
    MaxStagnant_PSO: int = 100,
    random_seed: int = 24050123130059,
    progress_callback=None,
) -> dict:
    """Tahap 1: Optimasi PSO-V Global mencari pusat klaster awal optimal V^(0)."""
    rng = np.random.default_rng(random_seed)
    p = X.shape[1]
    X_min, X_max = np.min(X, axis=0), np.max(X, axis=0)
    S = c * p

    Min_s, Max_s = np.tile(X_min, c), np.tile(X_max, c)
    gamma_max = (delta_val * (Max_s - Min_s)).reshape(S, 1)

    Z = rng.uniform(Min_s, Max_s, size=(N_pop, S)).T
    Gamma = np.zeros((S, N_pop), dtype=float)
    J_vals, fitness = evaluasi_fitnes_psov(X, Z, c, m)

    pbest, pbest_fit = Z.copy(), fitness.copy()
    idx_gbest = int(np.argmax(pbest_fit))
    gbest = pbest[:, idx_gbest : idx_gbest + 1].copy()
    gbest_fit = float(pbest_fit[idx_gbest])

    riwayat_fitnes = [{"Iterasi": 0, "Fitnes_Gbest": gbest_fit, "J_Gbest": float(1.0 / gbest_fit)}]

    t_pso, stagnan = 0, 0
    while True:
        t_pso += 1
        gbest_fit_prev = gbest_fit
        omega_t = omega_max + ((omega_0 - omega_max) * (MaxIter_PSO - t_pso)) / MaxIter_PSO
        r1 = rng.uniform(0.0, 1.0, size=(N_pop, S)).T
        r2 = rng.uniform(0.0, 1.0, size=(N_pop, S)).T

        Gamma_tilde = omega_t * Gamma + phi_1 * r1 * (pbest - Z) + phi_2 * r2 * (gbest - Z)
        Gamma = np.clip(Gamma_tilde, -gamma_max, gamma_max)
        Z = Z + Gamma
        J_vals, fitness = evaluasi_fitnes_psov(X, Z, c, m)

        lebih_baik = fitness > pbest_fit
        pbest[:, lebih_baik] = Z[:, lebih_baik]
        pbest_fit[lebih_baik] = fitness[lebih_baik]

        idx_baru = int(np.argmax(pbest_fit))
        if pbest_fit[idx_baru] > gbest_fit:
            gbest = pbest[:, idx_baru : idx_baru + 1].copy()
            gbest_fit = float(pbest_fit[idx_baru])
            idx_gbest = idx_baru

        riwayat_fitnes.append(
            {"Iterasi": t_pso, "Fitnes_Gbest": gbest_fit, "J_Gbest": float(1.0 / gbest_fit)}
        )

        if progress_callback and (t_pso % 25 == 0):
            progress_callback(min(t_pso / max(MaxStagnant_PSO * 3, 100), 0.95), t_pso, gbest_fit)

        stagnan = stagnan + 1 if abs(gbest_fit - gbest_fit_prev) < epsilon_PSO else 0
        if stagnan >= MaxStagnant_PSO or t_pso >= MaxIter_PSO:
            break

    return {
        "V0": gbest.reshape(c, p),
        "t_pso": t_pso,
        "gbest_fit_awal": riwayat_fitnes[0]["Fitnes_Gbest"],
        "gbest_fit_akhir": gbest_fit,
        "riwayat_fitnes": pd.DataFrame(riwayat_fitnes),
    }


def jalankan_lfgwc(
    X: np.ndarray,
    W_dstd: np.ndarray,
    c: int,
    beta_val: float = 0.25,
    m: float = 2.0,
    epsilon_LFGWC: float = 1e-6,
    MaxIter_LFGWC: int = 10000,
    V0: np.ndarray | None = None,
    random_seed: int = 24050123130059,
) -> dict:
    """
    Tahap 2 (atau Mandiri): Klasterisasi Spasial LFGWC hingga konvergen.
    Jika V0=None (mode LFGWC saja), menginisialisasi V0 acak terdistribusi seragam pada rentang data.
    """
    n, p = X.shape
    alpha_val = 1.0 - beta_val

    if V0 is None:
        rng = np.random.default_rng(random_seed)
        X_min, X_max = np.min(X, axis=0), np.max(X, axis=0)
        V0_use = rng.uniform(X_min, X_max, size=(c, p))
    else:
        V0_use = V0.copy()

    U0_non, _ = hitung_U_nonspasial(X, V0_use, m)
    U_prev = alpha_val * U0_non + beta_val * (W_dstd @ U0_non)

    # Hitung nilai fitnes awal V0 untuk kesetaraan grafik konvergensi
    _, fit_0 = evaluasi_fitnes_psov(X, V0_use.reshape(1, c * p).T, c, m)
    riwayat_lfgwc = [{"Iterasi": 0, "Fitnes_V": float(fit_0[0]), "Norm_Diff": np.nan}]

    t_lfgwc = 0
    V = V0_use.copy()
    U_curr = U_prev.copy()

    while True:
        t_lfgwc += 1
        um = U_prev ** m
        denom = np.sum(um, axis=0)[:, None]
        denom = np.where(denom == 0, 1e-15, denom)
        V = (um.T @ X) / denom

        U_non, _ = hitung_U_nonspasial(X, V, m)
        U_curr = alpha_val * U_non + beta_val * (W_dstd @ U_non)
        norm_diff = float(np.max(np.abs(U_curr - U_prev)))

        _, fit_t = evaluasi_fitnes_psov(X, V.reshape(1, c * p).T, c, m)
        riwayat_lfgwc.append(
            {"Iterasi": t_lfgwc, "Fitnes_V": float(fit_t[0]), "Norm_Diff": norm_diff}
        )

        if norm_diff < epsilon_LFGWC or t_lfgwc >= MaxIter_LFGWC:
            break
        U_prev = U_curr.copy()

    return {
        "V0": V0_use,
        "U": U_curr,
        "V": V,
        "t_lfgwc": t_lfgwc,
        "klaster": np.argmax(U_curr, axis=1) + 1,
        "max_u": np.max(U_curr, axis=1),
        "riwayat_lfgwc": pd.DataFrame(riwayat_lfgwc),
    }


def hitung_semua_indeks_validitas(
    X: np.ndarray, U_mat: np.ndarray, V_mat: np.ndarray, m: float = 2.0
) -> dict:
    """
    Menghitung indeks validitas utama IFV (Index of Fuzzy Validity) beserta
    indeks pembanding: PC, MPC, PE, dan Xie-Beni (XB).
    """
    n, c = U_mat.shape

    # 1. Index of Fuzzy Validity (IFV) — semakin besar semakin baik
    sd_max = float(np.max(cdist(V_mat, V_mat, metric="sqeuclidean")))
    sigma_d = float(np.mean(cdist(X, V_mat, metric="sqeuclidean")))
    U_safe = np.clip(U_mat, 1e-15, 1.0)
    suku_k = [
        np.mean(U_mat[:, k] ** 2) * ((np.log2(c) - np.mean(np.log2(U_safe[:, k]))) ** 2)
        for k in range(c)
    ]
    ifv = float(np.mean(suku_k) * (sd_max / max(sigma_d, 1e-15)))

    # 2. Partition Coefficient (PC) & Modified PC (MPC) — mendekati 1 semakin baik
    pc = float(np.sum(U_mat ** 2) / n)
    mpc = float(1.0 - (c / (c - 1.0)) * (1.0 - pc)) if c > 1 else pc

    # 3. Partition Entropy (PE) — mendekati 0 semakin baik
    pe = float(-np.sum(U_mat * np.log(U_safe)) / n)

    # 4. Xie-Beni Index (XB) — semakin kecil semakin baik
    dist_xv_sq = cdist(X, V_mat, metric="sqeuclidean")
    dist_vv_sq = cdist(V_mat, V_mat, metric="sqeuclidean")
    np.fill_diagonal(dist_vv_sq, np.inf)
    min_sep = float(np.min(dist_vv_sq))
    xb = float(np.sum((U_mat ** m) * dist_xv_sq) / (n * max(min_sep, 1e-15)))

    return {
        "IFV": round(ifv, 4),
        "SD_max": round(sd_max, 4),
        "Sigma_D": round(sigma_d, 4),
        "PC": round(pc, 4),
        "MPC": round(mpc, 4),
        "PE": round(pe, 4),
        "XB": round(xb, 4),
    }


# ==============================================================================
# 6. RINGKASAN KARAKTERISTIK TIAP KLASTER (PROFIL CEPAT)
# ==============================================================================
def buat_profil_klaster(
    df_anggota: pd.DataFrame,
    V_akhir_z: np.ndarray,
    V_akhir_asli: np.ndarray,
    kolom_x: list[str],
) -> list[dict]:
    """Menyusun profil karakteristik otomatis tiap klaster berdasarkan centroid Z-Score & asli."""
    c = V_akhir_z.shape[0]
    n_total = len(df_anggota)
    profil_list = []

    for k in range(c):
        sub = df_anggota[df_anggota["Klaster"] == (k + 1)]
        jml = len(sub)
        persen = (jml / n_total) * 100.0 if n_total > 0 else 0.0

        z_row = V_akhir_z[k]
        asli_row = V_akhir_asli[k]

        tinggi = [
            f"{kolom_x[j]} ({asli_row[j]:,.2f}; Z={z_row[j]:+.2f})"
            for j in range(len(kolom_x))
            if z_row[j] >= 0.50
        ]
        rendah = [
            f"{kolom_x[j]} ({asli_row[j]:,.2f}; Z={z_row[j]:+.2f})"
            for j in range(len(kolom_x))
            if z_row[j] <= -0.50
        ]
        sedang = [
            kolom_x[j] for j in range(len(kolom_x)) if -0.50 < z_row[j] < 0.50
        ]

        daftar_wilayah = [
            f"{r['Kab/Kota']} ({r['Provinsi']})" for _, r in sub.iterrows()
        ]

        profil_list.append(
            {
                "klaster": k + 1,
                "warna": PALET_KLASTER[k % len(PALET_KLASTER)],
                "jumlah_anggota": jml,
                "persentase": round(persen, 2),
                "dominan_tinggi": tinggi if tinggi else ["Tidak ada variabel menonjol di atas rata-rata (Z >= +0,50)"],
                "dominan_rendah": rendah if rendah else ["Tidak ada variabel menonjol di bawah rata-rata (Z <= -0,50)"],
                "variabel_moderat": sedang,
                "daftar_wilayah": daftar_wilayah,
            }
        )
    return profil_list


# ==============================================================================
# 7. VISUALISASI AKADEMIS (PETA KLASTER & GRAFIK KONVERGENSI FITNES)
# ==============================================================================
def plot_peta_klaster(
    df_final: pd.DataFrame,
    peta_final: gpd.GeoDataFrame,
    klaster_arr: np.ndarray,
    c: int,
    judul_peta: str = "Peta Sebaran Hasil Klaster Kabupaten/Kota di Pulau Sulawesi",
) -> plt.Figure:
    """Menghasilkan peta tematik klaster Sulawesi resolusi tinggi berlatar putih akademis."""
    gdf_plot = gpd.GeoDataFrame(
        df_final[["Provinsi", "Kab/Kota", "ID_Poligon"]].merge(
            peta_final[["ID_Poligon", "geometry"]], on="ID_Poligon", how="left"
        ),
        geometry="geometry",
        crs=peta_final.crs,
    )
    gdf_plot["Klaster"] = klaster_arr
    gdf_plot["geometry"] = gdf_plot.simplify(0.008)

    fig, ax = plt.subplots(figsize=(8.5, 9.5), facecolor="#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    # Gambar latar seluruh poligon Sulawesi (berguna bila pengguna memasukkan data sampel)
    peta_bg = peta_final.copy()
    peta_bg["geometry"] = peta_bg.simplify(0.008)
    peta_bg.plot(ax=ax, color="#E2E8F0", edgecolor="#94A3B8", linewidth=0.35)

    legenda = []
    for k in range(1, c + 1):
        warna = PALET_KLASTER[(k - 1) % len(PALET_KLASTER)]
        sub = gdf_plot[gdf_plot["Klaster"] == k]
        if not sub.empty:
            sub.plot(ax=ax, color=warna, edgecolor="#1E293B", linewidth=0.45)
        legenda.append(
            mpatches.Patch(
                facecolor=warna,
                edgecolor="#1E293B",
                linewidth=0.5,
                label=f"Klaster {k} ({len(sub)} Kab/Kota)",
            )
        )

    ax.legend(
        handles=legenda,
        title="Legenda Hasil Klaster",
        loc="lower left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9,
        title_fontsize=10,
    )
    ax.set_title(judul_peta, fontsize=12, fontweight="bold", color="#0F294A", pad=12)
    ax.set_xlabel("Longitude (BT)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Latitude (LS/LU)", fontsize=9.5, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
    plt.tight_layout()
    return fig


def plot_konvergensi_fitnes(
    df_riwayat: pd.DataFrame,
    kolom_iter: str,
    kolom_fitnes: str,
    judul_grafik: str,
) -> plt.Figure:
    """Menghasilkan grafik konvergensi nilai fungsi fitnes (monoton naik menuju optimum)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.0), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.plot(
        df_riwayat[kolom_iter],
        df_riwayat[kolom_fitnes],
        color="#1B365D",
        linewidth=2.0,
        marker="o" if len(df_riwayat) <= 35 else None,
        markersize=4,
        label="Nilai Fungsi Fitnes Terbaik",
    )

    fit_awal = df_riwayat[kolom_fitnes].iloc[0]
    fit_akhir = df_riwayat[kolom_fitnes].iloc[-1]
    iter_akhir = df_riwayat[kolom_iter].iloc[-1]

    ax.scatter([iter_akhir], [fit_akhir], color="#D73027", zorder=5, s=45)
    ax.annotate(
        f"Konvergen (t={iter_akhir})\nFitnes = {fit_akhir:.6f}",
        xy=(iter_akhir, fit_akhir),
        xytext=(-110, -28),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#0F294A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F1F5F9", edgecolor="#94A3B8"),
        arrowprops=dict(arrowstyle="->", color="#475569"),
    )

    ax.set_title(judul_grafik, fontsize=11, fontweight="bold", color="#0F294A", pad=10)
    ax.set_xlabel("Iterasi ke-t", fontsize=9.5, color="#334155")
    ax.set_ylabel("Nilai Fungsi Fitnes f(z)", fontsize=9.5, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    return fig


# ==============================================================================
# 8. EKSPOR PAKET HASIL (MULTI-SHEET EXCEL & PDF PANDUAN PENGGUNA)
# ==============================================================================
def ekspor_paket_excel(paket_sheets: dict[str, pd.DataFrame]) -> bytes:
    """Mengemas seluruh tabel rekap parameter, validitas, centroid, dan hasil klaster ke Excel (.xlsx)."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for nama_sheet, df_tab in paket_sheets.items():
            if df_tab is not None and not df_tab.empty:
                nama_bersih = re.sub(r"[\\/*?:\[\]]", "_", nama_sheet)[:31]
                df_tab.to_excel(writer, sheet_name=nama_bersih, index=False)
    return buffer.getvalue()


def buat_pdf_panduan_gui() -> bytes:
    """Membuat dokumen PDF Petunjuk Penggunaan & Glosarium GUI untuk diunduh pengguna."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Judul
    pdf.set_font("Times", "B", 15)
    pdf.set_text_color(15, 41, 74)
    pdf.cell(0, 9, "PETUNJUK PENGGUNAAN & GLOSARIUM SISTEM", ln=True, align="C")
    pdf.set_font("Times", "B", 12)
    pdf.cell(0, 7, "Analisis Klaster Spasial LFGWC dan LFGWC-PSO-V Pulau Sulawesi", ln=True, align="C")
    pdf.ln(5)

    def tambah_subjudul(teks):
        pdf.set_font("Times", "B", 11)
        pdf.set_text_color(27, 54, 93)
        pdf.cell(0, 7, teks, ln=True)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Times", "", 10.5)

    def tambah_paragraf(teks):
        pdf.multi_cell(0, 5.5, teks)
        pdf.ln(2.5)

    tambah_subjudul("1. Cakupan Wilayah dan Ketentuan Input Data")
    tambah_paragraf(
        "Aplikasi ini dirancang khusus untuk analisis pengelompokan spasial Kabupaten/Kota di Pulau Sulawesi "
        "(6 Provinsi: Sulawesi Utara, Sulawesi Tengah, Sulawesi Selatan, Sulawesi Tenggara, Gorontalo, dan Sulawesi Barat). "
        "Pengguna dapat memuat data melalui 3 cara: (a) Data Default Skripsi, (b) Tautan Google Spreadsheet publik "
        "(akses siapa saja pelihat), atau (c) Unggah file Excel (.xlsx) / CSV dengan kolom wajib 'Provinsi', 'Kab/Kota', "
        "serta minimal 2 kolom variabel numerik."
    )

    tambah_subjudul("2. Validasi Otomatis Sebelum Eksekusi")
    tambah_paragraf(
        "Sebelum perhitungan dijalankan, sistem memeriksa: (1) Kecocokan nama Provinsi dan Kabupaten/Kota terhadap "
        "81 poligon referensi BIG Pulau Sulawesi beserta fitur koreksi otomatis untuk perbedaan ejaan; "
        "(2) Deteksi nilai kosong (missing value); (3) Deteksi variabel bervariansi nol; dan (4) Kewajaran parameter "
        "jumlah klaster c terhadap jumlah wilayah n."
    )

    tambah_subjudul("3. Tahapan Analisis")
    tambah_paragraf(
        "- Jika pengguna memilih 'Data Sampel', sistem menjalankan Uji KMO dan Bartlett's Test sebelum uji VIF.\n"
        "- Pada mode 'LFGWC-PSO-V', Tahap 1 menjalankan optimasi global PSO-V untuk memperoleh pusat klaster awal "
        "optimal V^(0), lalu Tahap 2 menjalankan LFGWC hingga konvergen.\n"
        "- Pada mode 'LFGWC Saja', algoritma langsung menginisialisasi pusat awal dan menjalankan iterasi spasial LFGWC."
    )

    tambah_subjudul("4. Glosarium Singkat Parameter dan Indeks")
    glosarium = [
        ("m (Fuzzifier)", "Eksponen pembobot keanggotaan fuzzy (umumnya m = 2)."),
        ("beta (Bobot Spasial)", "Proporsi pengaruh ketetanggaan spasial (0 <= beta <= 1), dengan alpha = 1 - beta."),
        ("d_thr (Ambang Jarak)", "Radius jarak lokal (km) penentu tetangga spasial. Nilai 'Optimal' adalah jarak maksimum dari tetangga terdekat pertama seluruh wilayah."),
        ("N_pop & delta (PSO-V)", "Jumlah partikel populasi PSO dan koefisien batas kecepatan maksimum partikel."),
        ("Fungsi Fitnes f(z)", "Kebalikan dari fungsi objektif J_LFGWC (f = 1/J); nilai semakin besar menandakan solusi semakin optimal."),
        ("IFV", "Index of Fuzzy Validity; indeks validitas klaster utama (nilai IFV terbesar menunjukkan partisi klaster paling optimal)."),
        ("Uji KMO & VIF", "KMO mengukur kecukupan sampel (>= 0,50 layak); VIF mengukur multikolinearitas antarvariabel (< 10 memenuhi asumsi)."),
    ]
    for istilah, arti in glosarium:
        pdf.set_font("Times", "B", 10)
        pdf.cell(45, 5.5, f"- {istilah}:", ln=False)
        pdf.set_font("Times", "", 10)
        pdf.multi_cell(0, 5.5, arti)

    return bytes(pdf.output())
