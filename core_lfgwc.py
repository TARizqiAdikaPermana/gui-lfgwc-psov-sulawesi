import difflib
import io
import os
import re
import zipfile
from urllib.parse import quote

import gdown
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import chi2

# ==============================================================================
# KONSTANTA WILAYAH INDONESIA & PALET WARNA KLASTER
# ==============================================================================
PULAU_PROVINSI_INDONESIA = {
    "Sumatera": [
        "ACEH",
        "SUMATERA UTARA",
        "SUMATERA BARAT",
        "RIAU",
        "JAMBI",
        "SUMATERA SELATAN",
        "BENGKULU",
        "LAMPUNG",
        "KEPULAUAN BANGKA BELITUNG",
        "KEPULAUAN RIAU",
    ],
    "Jawa": [
        "DKI JAKARTA",
        "JAWA BARAT",
        "JAWA TENGAH",
        "DAERAH ISTIMEWA YOGYAKARTA",
        "JAWA TIMUR",
        "BANTEN",
    ],
    "Bali & Nusa Tenggara": [
        "BALI",
        "NUSA TENGGARA BARAT",
        "NUSA TENGGARA TIMUR",
    ],
    "Kalimantan": [
        "KALIMANTAN BARAT",
        "KALIMANTAN TENGAH",
        "KALIMANTAN SELATAN",
        "KALIMANTAN TIMUR",
        "KALIMANTAN UTARA",
    ],
    "Sulawesi": [
        "SULAWESI UTARA",
        "SULAWESI TENGAH",
        "SULAWESI SELATAN",
        "SULAWESI TENGGARA",
        "GORONTALO",
        "SULAWESI BARAT",
    ],
    "Maluku": [
        "MALUKU",
        "MALUKU UTARA",
    ],
    "Papua": [
        "PAPUA",
        "PAPUA BARAT",
        "PAPUA SELATAN",
        "PAPUA TENGAH",
        "PAPUA PEGUNUNGAN",
        "PAPUA BARAT DAYA",
    ],
}

MAPPING_PROVINSI_DEFAULT = {
    "DI YOGYAKARTA": "DAERAH ISTIMEWA YOGYAKARTA",
    "D.I. YOGYAKARTA": "DAERAH ISTIMEWA YOGYAKARTA",
    "YOGYAKARTA": "DAERAH ISTIMEWA YOGYAKARTA",
    "DIY": "DAERAH ISTIMEWA YOGYAKARTA",
    "JAKARTA": "DKI JAKARTA",
    "D.K.I. JAKARTA": "DKI JAKARTA",
    "BANGKA BELITUNG": "KEPULAUAN BANGKA BELITUNG",
    "KEP. BANGKA BELITUNG": "KEPULAUAN BANGKA BELITUNG",
    "BABEL": "KEPULAUAN BANGKA BELITUNG",
    "KEP. RIAU": "KEPULAUAN RIAU",
    "KEPRI": "KEPULAUAN RIAU",
    "NTB": "NUSA TENGGARA BARAT",
    "NTT": "NUSA TENGGARA TIMUR",
    "NAD": "ACEH",
    "NANGGROE ACEH DARUSSALAM": "ACEH",
    "SUMUT": "SUMATERA UTARA",
    "SUMBAR": "SUMATERA BARAT",
    "SUMSEL": "SUMATERA SELATAN",
    "KALBAR": "KALIMANTAN BARAT",
    "KALTENG": "KALIMANTAN TENGAH",
    "KALSEL": "KALIMANTAN SELATAN",
    "KALTIM": "KALIMANTAN TIMUR",
    "KALTARA": "KALIMANTAN UTARA",
    "SULUT": "SULAWESI UTARA",
    "SULTENG": "SULAWESI TENGAH",
    "SULSEL": "SULAWESI SELATAN",
    "SULTRA": "SULAWESI TENGGARA",
    "SULBAR": "SULAWESI BARAT",
    "MALUT": "MALUKU UTARA",
    "PAPBAR": "PAPUA BARAT",
}

MAPPING_KAB_DEFAULT = {
    "Kepulauan Siau Tagulandang Biaro": "Kep. Siau Tagulandang Biaro",
    "Kepulauan Sitaro": "Kep. Siau Tagulandang Biaro",
    "Sitaro": "Kep. Siau Tagulandang Biaro",
    "Kota Baubau": "Kota Bau Bau",
    "Bau-Bau": "Kota Bau Bau",
    "Baubau": "Kota Bau Bau",
    "Palu": "Kota Palu",
    "Tojo Una-Una": "Tojo Una Una",
    "Tolitoli": "Toli-Toli",
    "Pangkajene dan Kepulauan": "Pangkajene Kepulauan",
    "Pangkep": "Pangkajene Kepulauan",
    "Parepare": "Kota Parepare",
    "Pare-Pare": "Kota Parepare",
    "Makassar": "Kota Makassar",
    "Kendari": "Kota Kendari",
    "Manado": "Kota Manado",
    "Bitung": "Kota Bitung",
    "Tomohon": "Kota Tomohon",
    "Kotamobagu": "Kota Kotamobagu",
    "Gorontalo": "Kota Gorontalo",
}

DEFAULT_SHEET_ID = "1Y6fuxmx3ev_sD16y0nJhIyzQpWlGhfZAaQzF0V1j1uw"
DEFAULT_SHEET_NAME = "Sulawesi"
DEFAULT_GDB_ID = "1Swu_qcJl_i8CtltIv6a-f3sQqbF2ze7S"

# Palet warna template utama (7 warna kontras tinggi & ramah buta warna)
PALET_DASAR_7 = [
    "#08306B",  # Biru Tua Akademis
    "#FDAE61",  # Oranye Lembut
    "#762A83",  # Ungu Tua
    "#41AB5D",  # Hijau Zamrud
    "#D73027",  # Merah Bata
    "#E6AB02",  # Emas / Mustard
    "#2171B5",  # Biru Cerah
]


def dapatkan_palet_klaster(jumlah_klaster: int) -> list[str]:
    """Menghasilkan daftar warna unik dari template; otomatis memperluas jika klaster > 7."""
    k_req = max(1, int(jumlah_klaster))
    if k_req <= len(PALET_DASAR_7):
        return PALET_DASAR_7[:k_req]

    warna_list = list(PALET_DASAR_7)
    cmap_tab20 = plt.get_cmap("tab20")
    for idx in range(cmap_tab20.N):
        hex_c = mcolors.to_hex(cmap_tab20(idx)).upper()
        if hex_c not in warna_list:
            warna_list.append(hex_c)
        if len(warna_list) >= k_req:
            return warna_list[:k_req]

    sisa = k_req - len(warna_list)
    hues = np.linspace(0.0, 0.92, sisa, endpoint=False)
    for h in hues:
        rgb = mcolors.hsv_to_rgb((float(h), 0.72, 0.82))
        warna_list.append(mcolors.to_hex(rgb).upper())
    return warna_list[:k_req]


# ==============================================================================
# 1. PARSER SKENARIO MULTI-PARAMETER & KONVERSI NUMERIK FLEKSIBEL
# ==============================================================================
def ke_float(val):
    """Mengonversi nilai string/numerik secara fleksibel (titik/koma desimal & ribuan)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    teks = str(val).strip()
    if teks == "" or teks.lower() in {"nan", "null", "none", "-", "n/a", "na", "#n/a", "inf", "-inf"}:
        return np.nan

    teks = re.sub(r"[^\d.,+\-eE]", "", teks)
    if teks in {"", ".", ",", "-", "+"}:
        return np.nan

    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", teks):
        try:
            return float(teks)
        except ValueError:
            return np.nan

    if "," in teks and "." in teks:
        teks_norm = teks.replace(".", "").replace(",", ".") if teks.rfind(",") > teks.rfind(".") else teks.replace(",", "")
    elif "," in teks:
        bagian = teks.split(",")
        if len(bagian) == 2 and len(bagian[1]) == 3 and bagian[1].isdigit():
            teks_norm = teks.replace(",", "")
        elif len(bagian) > 2 and all(len(b) == 3 for b in bagian[1:]):
            teks_norm = teks.replace(",", "")
        else:
            teks_norm = teks.replace(",", ".")
    elif "." in teks:
        bagian = teks.split(".")
        if len(bagian) > 2 and all(len(b) == 3 for b in bagian[1:]):
            teks_norm = teks.replace(".", "")
        elif len(bagian) == 2 and len(bagian[1]) == 3 and bagian[1].isdigit():
            angka_int = float(teks.replace(".", ""))
            angka_dec = float(teks)
            teks_norm = teks.replace(".", "") if angka_int >= 1000 and angka_dec < 10 else teks
        else:
            teks_norm = teks
    else:
        teks_norm = teks

    try:
        return float(teks_norm)
    except ValueError:
        return np.nan


def parse_input_skenario(
    teks_input: str,
    nama_param: str,
    tipe: str = "float",
    min_val: float | None = None,
    max_val: float | None = None,
    inklusi_min: bool = True,
    inklusi_max: bool = True,
) -> tuple[list, str | None]:
    """
    Mem-parsing input satu nilai maupun banyak nilai dalam tanda kurung dengan pemisah ';'.
    Contoh: '2' atau '(2;3;4,5)'. Desimal mendukung koma (,) maupun titik (.).
    """
    raw = str(teks_input).strip()
    if not raw:
        return [], f"Parameter '{nama_param}' tidak boleh kosong."

    if raw.startswith("(") or raw.endswith(")"):
        if not (raw.startswith("(") and raw.endswith(")")):
            return [], f"Format kurung pada '{nama_param}' tidak lengkap. Gunakan contoh: (2;3;4,5)."
        isi = raw[1:-1].strip()
        if not isi:
            return [], f"Isi skenario di dalam kurung pada '{nama_param}' kosong."
        bagian_list = [b.strip() for b in isi.split(";")]
    else:
        if ";" in raw:
            return [], f"Untuk lebih dari satu nilai pada '{nama_param}', gunakan tanda kurung, contoh: ({raw})."
        bagian_list = [raw]

    if any(b == "" for b in bagian_list):
        return [], f"Terdapat pemisah ';' berlebih atau elemen kosong pada '{nama_param}'."

    hasil_nilai = []
    for item in bagian_list:
        item_norm = item.replace(",", ".")
        try:
            val_f = float(item_norm)
        except ValueError:
            return [], f"Nilai '{item}' pada '{nama_param}' bukan angka yang valid."

        if np.isnan(val_f) or np.isinf(val_f):
            return [], f"Nilai '{item}' pada '{nama_param}' tidak valid."

        if tipe == "int":
            if not val_f.is_integer():
                return [], f"Parameter '{nama_param}' harus berupa bilangan bulat (ditemukan: '{item}')."
            val_conv = int(round(val_f))
        else:
            val_conv = float(val_f)

        if min_val is not None:
            if inklusi_min and val_conv < min_val:
                return [], f"Nilai '{item}' pada '{nama_param}' di luar rentang (minimal {min_val})."
            if (not inklusi_min) and val_conv <= min_val:
                return [], f"Nilai '{item}' pada '{nama_param}' di luar rentang (harus > {min_val})."

        if max_val is not None:
            if inklusi_max and val_conv > max_val:
                return [], f"Nilai '{item}' pada '{nama_param}' di luar rentang (maksimal {max_val})."
            if (not inklusi_max) and val_conv >= max_val:
                return [], f"Nilai '{item}' pada '{nama_param}' di luar rentang (harus < {max_val})."

        if val_conv not in hasil_nilai:
            hasil_nilai.append(val_conv)

    return hasil_nilai, None


def baca_tabel_fleksibel(sumber, nama_sheet: str = "", tipe_file: str | None = None) -> pd.DataFrame:
    """
    Membaca CSV/URL/Excel sebagai string mentah lalu membersihkan baris/kolom kosong total.
    Jika nama_sheet dikosongkan pada Excel, otomatis membaca sheet pertama.
    """
    sheet_bersih = str(nama_sheet).strip() if nama_sheet is not None else ""
    if isinstance(sumber, str):
        df = pd.read_csv(sumber, dtype=str, keep_default_na=False)
    else:
        nama_file = (tipe_file or getattr(sumber, "name", "")).lower()
        if nama_file.endswith(".csv"):
            df = pd.read_csv(sumber, dtype=str, keep_default_na=False)
        else:
            excel_file = pd.ExcelFile(sumber)
            if sheet_bersih and sheet_bersih in excel_file.sheet_names:
                sheet_pilih = sheet_bersih
            else:
                sheet_pilih = excel_file.sheet_names[0]
            df = pd.read_excel(excel_file, sheet_name=sheet_pilih, dtype=str)

    df = df.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else str(v).strip()))
    df = df[df.apply(lambda r: any(val != "" for val in r), axis=1)].copy()
    kol_valid = [
        c for c in df.columns
        if not (str(c).strip() == "" and (df[c] == "").all())
    ]
    return df[kol_valid].reset_index(drop=True)


def bulat4(df: pd.DataFrame) -> pd.DataFrame:
    """Membulatkan seluruh kolom bertipe float menjadi 4 angka di belakang koma."""
    out = df.copy()
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(4)
    return out


def ekstrak_url_gsheet(url_atau_id: str, nama_sheet_default: str = "") -> str:
    """
    Mengonversi URL Google Spreadsheet publik menjadi tautan ekspor CSV.
    Jika nama_sheet kosong dan tidak ada gid pada URL, otomatis mengakses sheet pertama.
    """
    teks = url_atau_id.strip()
    match_id = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", teks)
    sheet_id = match_id.group(1) if match_id else teks

    sheet_bersih = str(nama_sheet_default).strip() if nama_sheet_default else ""
    if sheet_bersih:
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={quote(sheet_bersih)}"

    match_gid = re.search(r"[#&?]gid=([0-9]+)", teks)
    if match_gid:
        gid = match_gid.group(1)
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&gid={gid}"

    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv"


# ==============================================================================
# 2. PEMUATAN DATA SPASIAL BERSIH (SELURUH INDONESIA)
# ==============================================================================
def bersihkan_geodatabase_indonesia(
    peta_gdb: gpd.GeoDataFrame,
    daftar_provinsi: list[str] | None = None,
) -> gpd.GeoDataFrame:
    """Membersihkan batas administrasi Kabupaten/Kota BIG untuk seluruh Indonesia."""
    gdf = peta_gdb.copy()
    gdf.geometry = gdf.geometry.force_2d()

    gdf["WADMPR"] = gdf["WADMPR"].fillna("").astype(str).str.strip().str.upper()
    gdf["WADMKK"] = gdf["WADMKK"].fillna("").astype(str).str.strip()

    if daftar_provinsi:
        prov_set = {p.strip().upper() for p in daftar_provinsi}
        gdf = gdf[gdf["WADMPR"].isin(prov_set)].copy()
    else:
        gdf = gdf[gdf["WADMPR"] != ""].copy()

    gdf = gdf.reset_index(drop=True)
    mask_kosong = (gdf["WADMKK"] == "") | (gdf["WADMPR"] == "")
    gdf_bernama = gdf[~mask_kosong].copy()

    peta_bersih = gdf_bernama.dissolve(by=["WADMKK", "WADMPR"], as_index=False)
    peta_bersih["ID_Poligon"] = np.arange(1, len(peta_bersih) + 1)

    titik_rep = peta_bersih.geometry.representative_point()
    peta_bersih["Longitude"] = titik_rep.x
    peta_bersih["Latitude"] = titik_rep.y
    return peta_bersih


def muat_data_spasial_indonesia(
    path_geojson_indonesia: str = "data/indonesia_kabkota_clean.geojson",
    path_geojson_sulawesi: str = "data/sulawesi_81_clean.geojson",
    gdb_drive_id: str = DEFAULT_GDB_ID,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Memuat peta bersih seluruh Indonesia dari repo GeoJSON (atau fallback lokal/GDB)."""
    if os.path.exists(path_geojson_indonesia):
        peta_indo = gpd.read_file(path_geojson_indonesia)
        if "ID_Poligon" not in peta_indo.columns:
            peta_indo["ID_Poligon"] = np.arange(1, len(peta_indo) + 1)
        if "Longitude" not in peta_indo.columns or "Latitude" not in peta_indo.columns:
            titik = peta_indo.geometry.representative_point()
            peta_indo["Longitude"] = titik.x
            peta_indo["Latitude"] = titik.y
        return peta_indo, {
            "sumber": "GeoJSON Bersih Nasional (data/indonesia_kabkota_clean.geojson)",
            "total_wilayah": len(peta_indo),
            "jumlah_provinsi": peta_indo["WADMPR"].nunique(),
        }

    if os.path.exists(path_geojson_sulawesi):
        peta_sul = gpd.read_file(path_geojson_sulawesi)
        if "ID_Poligon" not in peta_sul.columns:
            peta_sul["ID_Poligon"] = np.arange(1, len(peta_sul) + 1)
        if "Longitude" not in peta_sul.columns or "Latitude" not in peta_sul.columns:
            titik = peta_sul.geometry.representative_point()
            peta_sul["Longitude"] = titik.x
            peta_sul["Latitude"] = titik.y
        return peta_sul, {
            "sumber": "GeoJSON Sulawesi (81 Kab/Kota)",
            "total_wilayah": len(peta_sul),
            "jumlah_provinsi": peta_sul["WADMPR"].nunique(),
        }

    os.makedirs("data", exist_ok=True)
    path_zip = os.path.join("data", "BATASWILAYAH_KABKOTA.gdb.zip")
    if not os.path.exists(path_zip):
        gdown.download(id=gdb_drive_id, output=path_zip, quiet=True)

    peta_gdb = gpd.read_file(f"/vsizip/{path_zip}", layer="BATAS_KABKOTA_AR")
    peta_indo = bersihkan_geodatabase_indonesia(peta_gdb, daftar_provinsi=None)
    del peta_gdb
    return peta_indo, {
        "sumber": "Database Spasial BIG (.gdb.zip)",
        "total_wilayah": len(peta_indo),
        "jumlah_provinsi": peta_indo["WADMPR"].nunique(),
    }


# ==============================================================================
# 3. PENYERAGAMAN OTOMATIS & VALIDASI DATA TABULAR + SPASIAL
# ==============================================================================
def _normalisasi_teks_wilayah(teks: str) -> str:
    s = re.sub(r"\s+", " ", str(teks).strip())
    s = re.sub(r"^(Provinsi|Prov\.?)\s+", "", s, flags=re.IGNORECASE).strip()
    return s


def validasi_dan_integrasi_data(
    df_raw: pd.DataFrame,
    peta_referensi: gpd.GeoDataFrame,
    koreksi_manual: dict | None = None,
) -> dict:
    """
    Mengakses khusus kolom 'Provinsi', 'Kab/Kota', dan variabel V1 s.d. Vp (j = 1, 2, ..., p).
    Melakukan penyeragaman otomatis pada Provinsi dan Kab/Kota sebelum pencocokan spasial.
    """
    hasil_val = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "df_final": None,
        "kolom_variabel": [],
        "kolom_v_asli": [],
        "tabel_mismatch": pd.DataFrame(),
        "tabel_penyeragaman": pd.DataFrame(),
        "info_missing": pd.DataFrame(),
        "var_nol": [],
    }

    if df_raw is None or df_raw.empty:
        hasil_val["valid"] = False
        hasil_val["errors"].append("Data input kosong.")
        return hasil_val

    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    kol_prov = next((c for c in df.columns if c.lower() in {"provinsi", "wadmpr"}), None)
    kol_kab = next(
        (c for c in df.columns if c.lower() in {"kab/kota", "kabupaten/kota", "kabupaten_kota", "kabupaten kota", "wadmkk"}),
        None,
    )

    if kol_prov is None or kol_kab is None:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            "Kolom wajib 'Provinsi' dan 'Kab/Kota' tidak ditemukan. Pastikan header tabel sesuai format."
        )
        return hasil_val

    pola_v = []
    for col in df.columns:
        cocok = re.fullmatch(r"[Vv]\s*([1-9][0-9]*)", col.strip())
        if cocok:
            pola_v.append((int(cocok.group(1)), col))

    if pola_v:
        pola_v.sort(key=lambda item: item[0])
        kolom_v_terurut = [col for _, col in pola_v]
        kolom_x_target = [f"X{idx_v}" for idx_v, _ in pola_v]
    else:
        pola_x = []
        for col in df.columns:
            cocok = re.fullmatch(r"[Xx]\s*([1-9][0-9]*)", col.strip())
            if cocok:
                pola_x.append((int(cocok.group(1)), col))
        pola_x.sort(key=lambda item: item[0])
        kolom_v_terurut = [col for _, col in pola_x]
        kolom_x_target = [f"X{idx_x}" for idx_x, _ in pola_x]

    if len(kolom_v_terurut) < 2:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Minimal diperlukan 2 kolom variabel berpola V1..Vp (terdeteksi: {len(kolom_v_terurut)})."
        )
        return hasil_val

    df_kerja = pd.DataFrame(
        {
            "Provinsi": df[kol_prov].astype(str).str.strip(),
            "Kab/Kota": df[kol_kab].astype(str).str.strip(),
        }
    )
    df_kerja = df_kerja[~((df_kerja["Provinsi"] == "") & (df_kerja["Kab/Kota"] == ""))].copy()

    for col_v, col_x in zip(kolom_v_terurut, kolom_x_target):
        df_kerja[col_x] = df.loc[df_kerja.index, col_v].apply(ke_float)

    hasil_val["kolom_v_asli"] = kolom_v_terurut
    hasil_val["kolom_variabel"] = kolom_x_target

    df_spasial = peta_referensi.drop(columns=["geometry"]).rename(
        columns={"WADMKK": "Kabupaten_Kota", "WADMPR": "Provinsi_Peta"}
    )
    daftar_prov_resmi = sorted(df_spasial["Provinsi_Peta"].str.upper().unique().tolist())

    gabungan_mapping_kab = {**MAPPING_KAB_DEFAULT}
    if koreksi_manual:
        gabungan_mapping_kab.update(koreksi_manual)

    log_seragam = []
    prov_baru_list = []
    kab_baru_list = []

    for _, row in df_kerja.iterrows():
        prov_asli = row["Provinsi"]
        kab_asli = row["Kab/Kota"]

        # 1. Penyeragaman Provinsi otomatis
        prov_bersih = _normalisasi_teks_wilayah(prov_asli).upper()
        prov_mapped = MAPPING_PROVINSI_DEFAULT.get(prov_bersih, prov_bersih)
        if prov_mapped not in daftar_prov_resmi:
            kandidat_p = difflib.get_close_matches(prov_mapped, daftar_prov_resmi, n=1, cutoff=0.78)
            if kandidat_p:
                prov_mapped = kandidat_p[0]
        prov_tampil = prov_mapped.title() if prov_mapped not in {"DKI JAKARTA"} else "DKI Jakarta"
        if prov_mapped == "DAERAH ISTIMEWA YOGYAKARTA":
            prov_tampil = "Daerah Istimewa Yogyakarta"

        # 2. Penyeragaman Kab/Kota otomatis
        kab_bersih = re.sub(r"^(Kab\.?|Kabupaten)\s+", "", kab_asli, flags=re.IGNORECASE).strip()
        kab_bersih = re.sub(r"^Kepulauan\s+", "Kep. ", kab_bersih, flags=re.IGNORECASE).strip()
        kab_bersih = re.sub(r"\s+", " ", kab_bersih)

        kab_mapped = next(
            (v for k, v in gabungan_mapping_kab.items() if k.lower() == kab_bersih.lower() or k.lower() == kab_asli.lower()),
            kab_bersih,
        )

        # Jika belum persis sama dengan peta referensi pada provinsi tersebut, coba fuzzy match tingkat tinggi (>= 0.82)
        sub_peta_prov = df_spasial[df_spasial["Provinsi_Peta"].str.upper() == prov_mapped]
        daftar_kab_ref = (
            sub_peta_prov["Kabupaten_Kota"].tolist()
            if not sub_peta_prov.empty
            else df_spasial["Kabupaten_Kota"].tolist()
        )
        ref_upper_map = {nama.upper(): nama for nama in daftar_kab_ref}

        if kab_mapped.upper() in ref_upper_map:
            kab_mapped = ref_upper_map[kab_mapped.upper()]
        else:
            kandidat_k = difflib.get_close_matches(kab_mapped, daftar_kab_ref, n=1, cutoff=0.82)
            if kandidat_k:
                kab_mapped = kandidat_k[0]

        if (prov_tampil.upper() != prov_asli.upper()) or (kab_mapped != kab_asli):
            log_seragam.append(
                {
                    "Provinsi_Input": prov_asli,
                    "Kab_Kota_Input": kab_asli,
                    "Provinsi_Diseragamkan": prov_tampil,
                    "Kab_Kota_Diseragamkan": kab_mapped,
                }
            )

        prov_baru_list.append(prov_tampil)
        kab_baru_list.append(kab_mapped)

    df_kerja["Provinsi"] = prov_baru_list
    df_kerja["Kab/Kota"] = kab_baru_list
    if log_seragam:
        hasil_val["tabel_penyeragaman"] = pd.DataFrame(log_seragam).drop_duplicates()

    dup_input = df_kerja[df_kerja.duplicated(subset=["Provinsi", "Kab/Kota"], keep=False)]
    if not dup_input.empty:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Terdapat duplikasi nama Kabupaten/Kota dalam data input: {', '.join(dup_input['Kab/Kota'].unique())}."
        )
        return hasil_val

    df_kerja["Key_Kab"] = df_kerja["Kab/Kota"].str.strip().str.upper()
    df_kerja["Key_Prov"] = df_kerja["Provinsi"].str.strip().str.upper()
    df_spasial["Key_Kab"] = df_spasial["Kabupaten_Kota"].str.strip().str.upper()
    df_spasial["Key_Prov"] = df_spasial["Provinsi_Peta"].str.strip().str.upper()

    cek = df_kerja.merge(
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
            f"Terdapat {len(mismatch)} nama Provinsi / Kabupaten/Kota yang belum dikenali pada peta referensi."
        )
        return hasil_val

    kol_spasial_ambil = ["Key_Kab", "Key_Prov", "ID_Poligon", "Longitude", "Latitude"]
    df_final = (
        df_kerja.merge(df_spasial[kol_spasial_ambil], on=["Key_Kab", "Key_Prov"], how="inner")
        .drop(columns=["Key_Kab", "Key_Prov"])
        .reset_index(drop=True)
    )

    mask_na = df_final[kolom_x_target].isna().any(axis=1)
    if mask_na.any():
        kol_bermasalah = [
            col_x for col_x in kolom_x_target if df_final.loc[mask_na, col_x].isna().any()
        ]
        hasil_val["info_missing"] = df_final.loc[mask_na, ["Provinsi", "Kab/Kota"] + kolom_x_target]
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Ditemukan nilai kosong / non-numerik pada {mask_na.sum()} wilayah "
            f"(kolom bermasalah: {', '.join(kol_bermasalah)})."
        )
        return hasil_val

    var_nol = [c for c in kolom_x_target if np.std(df_final[c].values, ddof=0) == 0]
    if var_nol:
        hasil_val["var_nol"] = var_nol
        hasil_val["valid"] = False
        hasil_val["errors"].append(f"Variabel bervariansi nol: {', '.join(var_nol)}.")
        return hasil_val

    if df_final["Provinsi"].nunique() > 1:
        pulau_terdeteksi = set()
        for prov_u in df_final["Provinsi"].str.upper().unique():
            for nama_pulau, daftar_p in PULAU_PROVINSI_INDONESIA.items():
                if prov_u in daftar_p:
                    pulau_terdeteksi.add(nama_pulau)
        if len(pulau_terdeteksi) > 1:
            hasil_val["warnings"].append(
                f"Wilayah input mencakup lebih dari satu pulau ({', '.join(sorted(pulau_terdeteksi))}). "
                "Jarak spasial dihitung antar koordinat seluruh wilayah pada dataset."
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
    paksa_kmo: bool = False,
) -> dict:
    """Menghitung statistik deskriptif, Z-Score, uji KMO & Bartlett, serta VIF."""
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

    kmo_result = None
    if (not is_populasi) or paksa_kmo:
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
            kategori_kmo = "Sangat Baik (>= 0,80)"
        elif kmo_overall >= 0.70:
            kategori_kmo = "Baik (0,70 - 0,79)"
        elif kmo_overall >= 0.60:
            kategori_kmo = "Cukup (0,60 - 0,69)"
        elif kmo_overall >= 0.50:
            kategori_kmo = "Batas Minimum Layak (0,50 - 0,59)"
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
# 5. MATRIKS SPASIAL, PSO-V, LFGWC, DAN INDEKS VALIDITAS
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
                "Maksimum": int(np.max(n_murni)),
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
    _, fitness = evaluasi_fitnes_psov(X, Z, c, m)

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
        _, fitness = evaluasi_fitnes_psov(X, Z, c, m)

        lebih_baik = fitness > pbest_fit
        pbest[:, lebih_baik] = Z[:, lebih_baik]
        pbest_fit[lebih_baik] = fitness[lebih_baik]

        idx_baru = int(np.argmax(pbest_fit))
        if pbest_fit[idx_baru] > gbest_fit:
            gbest = pbest[:, idx_baru : idx_baru + 1].copy()
            gbest_fit = float(pbest_fit[idx_baru])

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
    """Tahap 2: Klasterisasi Spasial LFGWC dari pusat awal V^(0) hasil PSO-V hingga konvergen."""
    _, p = X.shape
    alpha_val = 1.0 - beta_val

    if V0 is None:
        rng = np.random.default_rng(random_seed)
        X_min, X_max = np.min(X, axis=0), np.max(X, axis=0)
        V0_use = rng.uniform(X_min, X_max, size=(c, p))
    else:
        V0_use = V0.copy()

    U0_non, _ = hitung_U_nonspasial(X, V0_use, m)
    U_prev = alpha_val * U0_non + beta_val * (W_dstd @ U0_non)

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
    """Menghitung IFV beserta indeks pembanding: PC, MPC, PE, dan Xie-Beni (XB)."""
    n, c = U_mat.shape

    sd_max = float(np.max(cdist(V_mat, V_mat, metric="sqeuclidean")))
    sigma_d = float(np.mean(cdist(X, V_mat, metric="sqeuclidean")))
    U_safe = np.clip(U_mat, 1e-15, 1.0)
    suku_k = [
        np.mean(U_mat[:, k] ** 2) * ((np.log2(max(c, 2)) - np.mean(np.log2(U_safe[:, k]))) ** 2)
        for k in range(c)
    ]
    ifv = float(np.mean(suku_k) * (sd_max / max(sigma_d, 1e-15)))

    pc = float(np.sum(U_mat ** 2) / n)
    mpc = float(1.0 - (c / (c - 1.0)) * (1.0 - pc)) if c > 1 else pc
    pe = float(-np.sum(U_mat * np.log(U_safe)) / n)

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
    palet_warna: list[str] | None = None,
) -> list[dict]:
    """Menyusun profil karakteristik otomatis tiap klaster berdasarkan centroid Z-Score & asli."""
    c = V_akhir_z.shape[0]
    n_total = len(df_anggota)
    palet = palet_warna if palet_warna and len(palet_warna) >= c else dapatkan_palet_klaster(c)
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
        sedang = [kolom_x[j] for j in range(len(kolom_x)) if -0.50 < z_row[j] < 0.50]

        daftar_wilayah = [f"{r['Kab/Kota']} ({r['Provinsi']})" for _, r in sub.iterrows()]

        profil_list.append(
            {
                "klaster": k + 1,
                "warna": palet[k],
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
    peta_referensi: gpd.GeoDataFrame,
    klaster_arr: np.ndarray,
    c: int,
    judul_peta: str = "Peta Sebaran Hasil Klaster",
) -> plt.Figure:
    """Menghasilkan peta tematik klaster otomatis menyesuaikan wilayah input & jumlah klaster c."""
    palet = dapatkan_palet_klaster(c)
    gdf_plot = gpd.GeoDataFrame(
        df_final[["Provinsi", "Kab/Kota", "ID_Poligon"]].merge(
            peta_referensi[["ID_Poligon", "geometry"]], on="ID_Poligon", how="left"
        ),
        geometry="geometry",
        crs=peta_referensi.crs,
    )
    gdf_plot["Klaster"] = klaster_arr
    gdf_plot["geometry"] = gdf_plot.simplify(0.008)

    prov_aktif = set(df_final["Provinsi"].str.strip().str.upper().unique())
    peta_bg = peta_referensi[peta_referensi["WADMPR"].str.strip().str.upper().isin(prov_aktif)].copy()
    if peta_bg.empty:
        peta_bg = peta_referensi.copy()
    peta_bg["geometry"] = peta_bg.simplify(0.008)

    fig, ax = plt.subplots(figsize=(8.5, 9.0), facecolor="#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    peta_bg.plot(ax=ax, color="#E2E8F0", edgecolor="#94A3B8", linewidth=0.35)

    legenda = []
    for k in range(1, c + 1):
        warna = palet[k - 1]
        sub = gdf_plot[gdf_plot["Klaster"] == k]
        if not sub.empty:
            sub.plot(ax=ax, color=warna, edgecolor="#1E293B", linewidth=0.45)
        legenda.append(
            mpatches.Patch(
                facecolor=warna,
                edgecolor="#1E293B",
                linewidth=0.5,
                label=f"Klaster {k} ({len(sub)} wilayah)",
            )
        )

    ax.legend(
        handles=legenda,
        title="Legenda Hasil Klaster",
        loc="best",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.5,
        title_fontsize=9.5,
    )
    ax.set_title(judul_peta, fontsize=11.5, fontweight="bold", color="#0F294A", pad=12)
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
    """Menghasilkan grafik konvergensi nilai fungsi fitnes."""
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
# 8. EKSPOR PAKET HASIL (MULTI-SHEET EXCEL & ZIP LENGKAP)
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


def ekspor_paket_zip(berkas_dict: dict[str, bytes]) -> bytes:
    """Mengemas seluruh file keluaran (Excel, CSV, Peta PNG, Grafik PNG) ke satu arsip ZIP."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for nama_file, konten_bytes in berkas_dict.items():
            if konten_bytes is not None:
                zf.writestr(nama_file, konten_bytes)
    return buffer.getvalue()
