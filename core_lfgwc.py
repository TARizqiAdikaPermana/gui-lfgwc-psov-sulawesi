import difflib
import io
import os
import re
from urllib.parse import quote

import gdown
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF
from scipy.spatial.distance import cdist
from scipy.stats import chi2

# ==============================================================================
# KONSTANTA WILAYAH INDONESIA & PALET WARNA DINAMIS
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

PROVINSI_SULAWESI = PULAU_PROVINSI_INDONESIA["Sulawesi"]

MAPPING_KAB_DEFAULT = {
    "Kepulauan Siau Tagulandang Biaro": "Kep. Siau Tagulandang Biaro",
    "Kota Baubau": "Kota Bau Bau",
    "Palu": "Kota Palu",
    "Tojo Una-Una": "Tojo Una Una",
    "Tolitoli": "Toli-Toli",
    "Kepulauan Sitaro": "Kep. Siau Tagulandang Biaro",
    "Bau-Bau": "Kota Bau Bau",
}

DEFAULT_SHEET_ID = "1Y6fuxmx3ev_sD16y0nJhIyzQpWlGhfZAaQzF0V1j1uw"
DEFAULT_SHEET_NAME = "Sulawesi"
DEFAULT_GDB_ID = "1Swu_qcJl_i8CtltIv6a-f3sQqbF2ze7S"

PALET_DASAR_7 = [
    "#08306B",
    "#FDAE61",
    "#762A83",
    "#41AB5D",
    "#D73027",
    "#E6AB02",
    "#2171B5",
]


def dapatkan_palet_klaster(jumlah_klaster: int) -> list[str]:
    """Menghasilkan daftar warna unik; jika > 7 klaster, otomatis memperluas palet."""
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
# 1. FUNGSI UTILITAS PEMBACAAN DATA FLEKSIBEL (TANPA UBAH DATASET ASLI)
# ==============================================================================
def ke_float(val):
    """
    Mengonversi nilai string/numerik secara fleksibel tanpa merusak dataset asli.
    Mendukung pemisah desimal titik/koma maupun pemisah ribuan titik/koma.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    teks = str(val).strip()
    if teks == "" or teks.lower() in {"nan", "null", "none", "-", "n/a", "na", "#n/a", "inf", "-inf"}:
        return np.nan

    # Bersihkan spasi dan simbol mata uang/persen jika ada
    teks = re.sub(r"[^\d.,+\-eE]", "", teks)
    if teks in {"", ".", ",", "-", "+"}:
        return np.nan

    # Jika ada notasi ilmiah murni
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", teks):
        try:
            return float(teks)
        except ValueError:
            return np.nan

    ada_koma = "," in teks
    ada_titik = "." in teks

    if ada_koma and ada_titik:
        # Pemisah yang muncul paling akhir dianggap desimal; lainnya ribuan
        if teks.rfind(",") > teks.rfind("."):
            teks_norm = teks.replace(".", "").replace(",", ".")
        else:
            teks_norm = teks.replace(",", "")
    elif ada_koma:
        bagian = teks.split(",")
        if len(bagian) == 2 and len(bagian[1]) == 3 and bagian[1].isdigit() and len(bagian[0].lstrip("+-")) >= 1:
            # Kemungkinan pemisah ribuan koma (misal: 26,890 atau 1,247)
            teks_norm = teks.replace(",", "")
        elif len(bagian) > 2 and all(len(b) == 3 for b in bagian[1:]):
            teks_norm = teks.replace(",", "")
        else:
            teks_norm = teks.replace(",", ".")
    elif ada_titik:
        bagian = teks.split(".")
        if len(bagian) > 2 and all(len(b) == 3 for b in bagian[1:]):
            # Pemisah ribuan titik berulang (misal: 1.247.912)
            teks_norm = teks.replace(".", "")
        elif len(bagian) == 2 and len(bagian[1]) == 3 and bagian[1].isdigit():
            # Jika tepat 3 digit di belakang titik pada angka besar (>= 1000), sering kali pemisah ribuan
            try:
                angka_tanpa_titik = float(teks.replace(".", ""))
                angka_dengan_titik = float(teks)
                teks_norm = teks.replace(".", "") if angka_tanpa_titik >= 1000 and angka_dengan_titik < 10 else teks
            except ValueError:
                teks_norm = teks
        else:
            teks_norm = teks
    else:
        teks_norm = teks

    try:
        return float(teks_norm)
    except ValueError:
        return np.nan


def baca_tabel_fleksibel(sumber, nama_sheet: str = "Sulawesi", tipe_file: str | None = None) -> pd.DataFrame:
    """
    Membaca CSV/URL/Excel sebagai string mentah (dtype=str) agar Google Sheets gviz
    atau Excel tidak mengosongkan sel campuran teks/angka, lalu membuang baris/kolom kosong total.
    """
    if isinstance(sumber, str):
        df = pd.read_csv(sumber, dtype=str, keep_default_na=False)
    else:
        nama_file = (tipe_file or getattr(sumber, "name", "")).lower()
        if nama_file.endswith(".csv"):
            df = pd.read_csv(sumber, dtype=str, keep_default_na=False)
        else:
            excel_file = pd.ExcelFile(sumber)
            sheet_pilih = nama_sheet if (nama_sheet and nama_sheet in excel_file.sheet_names) else excel_file.sheet_names[0]
            df = pd.read_excel(excel_file, sheet_name=sheet_pilih, dtype=str)

    # Bersihkan string kosong pada seluruh sel
    df = df.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else str(v).strip()))
    # Buang baris yang seluruh kolomnya kosong
    df = df[df.apply(lambda r: any(val != "" for val in r), axis=1)].copy()
    # Buang kolom yang namanya kosong dan seluruh isinya kosong
    kol_valid = [
        c for c in df.columns
        if not (str(c).strip() == "" and (df[c] == "").all())
    ]
    df = df[kol_valid].reset_index(drop=True)
    return df


def bulat4(df: pd.DataFrame) -> pd.DataFrame:
    """Membulatkan seluruh kolom bertipe float menjadi 4 angka di belakang koma."""
    out = df.copy()
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(4)
    return out


def ekstrak_url_gsheet(url_atau_id: str, nama_sheet_default: str = "Sulawesi") -> str:
    """Mengonversi URL Google Spreadsheet publik menjadi tautan ekspor CSV."""
    teks = url_atau_id.strip()
    match_id = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", teks)
    sheet_id = match_id.group(1) if match_id else teks

    match_gid = re.search(r"[#&?]gid=([0-9]+)", teks)
    if match_gid:
        gid = match_gid.group(1)
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&gid={gid}"
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={quote(nama_sheet_default)}"


# ==============================================================================
# 2. PEMBERSIHAN DATA SPASIAL BIG (SELURUH INDONESIA & SULAWESI)
# ==============================================================================
def bersihkan_geodatabase_indonesia(
    peta_gdb: gpd.GeoDataFrame,
    daftar_provinsi: list[str] | None = None,
) -> gpd.GeoDataFrame:
    """
    Membersihkan batas administrasi Kabupaten/Kota BIG untuk seluruh Indonesia
    (atau subset provinsi tertentu jika diberikan).
    """
    gdf = peta_gdb.copy()
    gdf.geometry = gdf.geometry.force_2d()

    if "WADMPR" in gdf.columns:
        gdf["WADMPR"] = gdf["WADMPR"].astype(str).str.strip().str.upper()
        if daftar_provinsi:
            prov_set = {p.strip().upper() for p in daftar_provinsi}
            gdf = gdf[gdf["WADMPR"].isin(prov_set)].copy()
        else:
            gdf = gdf[gdf["WADMPR"] != ""].copy()

    gdf = gdf.reset_index(drop=True)
    mask_kosong = gdf["WADMKK"].isna() | (gdf["WADMKK"].astype(str).str.strip() == "")
    gdf_bernama = gdf[~mask_kosong].copy()
    gdf_bernama["WADMKK"] = gdf_bernama["WADMKK"].astype(str).str.strip()

    peta_bersih = gdf_bernama.dissolve(by=["WADMKK", "WADMPR"], as_index=False)
    if "LUASWH" in gdf_bernama.columns:
        luas_agg = (
            gdf_bernama.groupby(["WADMKK", "WADMPR"], as_index=False)["LUASWH"]
            .apply(lambda s: np.nansum(s.apply(ke_float)))
        )
        if "LUASWH" in peta_bersih.columns:
            peta_bersih = peta_bersih.drop(columns=["LUASWH"])
        peta_bersih = peta_bersih.merge(luas_agg, on=["WADMKK", "WADMPR"], how="left")
    else:
        peta_bersih["LUASWH"] = peta_bersih.to_crs(epsg=6933).geometry.area / 1e6

    peta_bersih["Luas_Geometri_km2"] = peta_bersih.to_crs(epsg=6933).geometry.area / 1e6
    peta_bersih["Selisih_km2"] = np.abs(peta_bersih["LUASWH"] - peta_bersih["Luas_Geometri_km2"])
    peta_bersih["Selisih_%"] = np.where(
        peta_bersih["Luas_Geometri_km2"] > 0,
        (peta_bersih["Selisih_km2"] / peta_bersih["Luas_Geometri_km2"]) * 100.0,
        0.0,
    )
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
    """
    Memuat batas Kabupaten/Kota bersih untuk seluruh Indonesia.
    Jika file GeoJSON Indonesia belum ada, memproses dari GeoJSON Sulawesi atau mengunduh GDB BIG.
    """
    if os.path.exists(path_geojson_indonesia):
        peta_indo = gpd.read_file(path_geojson_indonesia)
        if "ID_Poligon" not in peta_indo.columns:
            peta_indo["ID_Poligon"] = np.arange(1, len(peta_indo) + 1)
        if "Longitude" not in peta_indo.columns or "Latitude" not in peta_indo.columns:
            titik = peta_indo.geometry.representative_point()
            peta_indo["Longitude"] = titik.x
            peta_indo["Latitude"] = titik.y
        return peta_indo, {
            "sumber": "Cache GeoJSON Nasional Indonesia",
            "total_wilayah": len(peta_indo),
            "jumlah_provinsi": peta_indo["WADMPR"].nunique(),
        }

    os.makedirs("data", exist_ok=True)
    path_zip = os.path.join("data", "BATASWILAYAH_KABKOTA.gdb.zip")
    if os.path.exists(path_zip):
        peta_gdb = gpd.read_file(f"/vsizip/{path_zip}", layer="BATAS_KABKOTA_AR")
        peta_indo = bersihkan_geodatabase_indonesia(peta_gdb, daftar_provinsi=None)
        del peta_gdb
        try:
            peta_indo.to_file(path_geojson_indonesia, driver="GeoJSON")
        except Exception:
            pass
        return peta_indo, {
            "sumber": "Database Spasial BIG (.gdb.zip) Seluruh Indonesia",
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
            "sumber": "Cache GeoJSON Sulawesi (81 Kab/Kota)",
            "total_wilayah": len(peta_sul),
            "jumlah_provinsi": peta_sul["WADMPR"].nunique(),
        }

    gdown.download(id=gdb_drive_id, output=path_zip, quiet=True)
    peta_gdb = gpd.read_file(f"/vsizip/{path_zip}", layer="BATAS_KABKOTA_AR")
    peta_indo = bersihkan_geodatabase_indonesia(peta_gdb, daftar_provinsi=None)
    del peta_gdb
    try:
        peta_indo.to_file(path_geojson_indonesia, driver="GeoJSON")
    except Exception:
        pass

    return peta_indo, {
        "sumber": "Database Spasial BIG (Unduhan Otomatis)",
        "total_wilayah": len(peta_indo),
        "jumlah_provinsi": peta_indo["WADMPR"].nunique(),
    }


# ==============================================================================
# 3. VALIDASI INPUT & INTEGRASI DATA TABULAR + SPASIAL (KHUSUS V1 s.d. Vp)
# ==============================================================================
def validasi_dan_integrasi_data(
    df_raw: pd.DataFrame,
    peta_referensi: gpd.GeoDataFrame,
    koreksi_manual: dict | None = None,
    batasi_sulawesi: bool = False,
) -> dict:
    """
    Memvalidasi format tabel dan mengintegrasikan hanya kolom wajib ('Provinsi', 'Kab/Kota')
    serta variabel berpola V1 s.d. Vp (j = 1, 2, ..., p; dipetakan ke X1..Xp).
    Kolom tambahan di luar itu diizinkan tetapi tidak diakses.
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
            "Kolom wajib 'Provinsi' dan 'Kab/Kota' tidak ditemukan. Pastikan header tabel sesuai template."
        )
        return hasil_val

    # Cari kolom variabel berpola V1, V2, ..., Vp secara berurutan (j = 1, 2, ..., p)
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

    # Ambil HANYA kolom identitas wajib dan variabel V1..Vp (mengabaikan kolom ekstra lain)
    df_kerja = pd.DataFrame(
        {
            "Provinsi": df[kol_prov].astype(str).str.strip(),
            "Kab/Kota": df[kol_kab].astype(str).str.strip(),
        }
    )
    # Buang baris yang Provinsi dan Kab/Kota-nya sama-sama kosong
    df_kerja = df_kerja[~((df_kerja["Provinsi"] == "") & (df_kerja["Kab/Kota"] == ""))].copy()

    for col_v, col_x in zip(kolom_v_terurut, kolom_x_target):
        df_kerja[col_x] = df.loc[df_kerja.index, col_v].apply(ke_float)

    hasil_val["kolom_v_asli"] = kolom_v_terurut
    hasil_val["kolom_variabel"] = kolom_x_target

    if batasi_sulawesi:
        mask_luar = ~df_kerja["Provinsi"].str.upper().isin(PROVINSI_SULAWESI)
        if mask_luar.any():
            wilayah_luar = df_kerja.loc[mask_luar, ["Provinsi", "Kab/Kota"]]
            hasil_val["valid"] = False
            hasil_val["errors"].append(
                f"Ditemukan {len(wilayah_luar)} baris di luar Pulau Sulawesi "
                f"({', '.join(wilayah_luar['Provinsi'].unique())}). Ubah filter wilayah ke 'Seluruh Indonesia / Bebas Pulau' jika ingin menganalisis lintas pulau."
            )
            return hasil_val

    # Penyeragaman otomatis nama Kabupaten/Kota + koreksi manual
    gabungan_mapping = {**MAPPING_KAB_DEFAULT}
    if koreksi_manual:
        gabungan_mapping.update(koreksi_manual)

    log_seragam = []
    nama_baru_list = []
    for _, row in df_kerja.iterrows():
        asli = row["Kab/Kota"]
        bersih = re.sub(r"^(Kab\.|Kabupaten)\s+", "", asli, flags=re.IGNORECASE).strip()
        mapped = next(
            (v for k, v in gabungan_mapping.items() if k.lower() == bersih.lower() or k.lower() == asli.lower()),
            bersih,
        )
        if mapped != asli:
            log_seragam.append(
                {"Provinsi": row["Provinsi"], "Nama_Input": asli, "Diseragamkan_Menjadi": mapped}
            )
        nama_baru_list.append(mapped)

    df_kerja["Kab/Kota"] = nama_baru_list
    if log_seragam:
        hasil_val["tabel_penyeragaman"] = pd.DataFrame(log_seragam).drop_duplicates()

    dup_input = df_kerja[df_kerja.duplicated(subset=["Provinsi", "Kab/Kota"], keep=False)]
    if not dup_input.empty:
        hasil_val["valid"] = False
        hasil_val["errors"].append(
            f"Terdapat duplikasi nama Kabupaten/Kota dalam data input: {', '.join(dup_input['Kab/Kota'].unique())}."
        )
        return hasil_val

    # Pencocokan dengan peta referensi (seluruh Indonesia atau subset yang dimuat)
    df_spasial = peta_referensi.drop(columns=["geometry"]).rename(
        columns={"WADMKK": "Kabupaten_Kota", "WADMPR": "Provinsi_Peta", "LUASWH": "Luas_BIG_km2"}
    )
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
            f"Terdapat {len(mismatch)} nama Kabupaten/Kota yang belum cocok dengan peta referensi. "
            "Perbaiki pada tabel koreksi nama di bawah sebelum melanjutkan."
        )
        return hasil_val

    kol_spasial_ambil = [
        "Key_Kab",
        "Key_Prov",
        "ID_Poligon",
        "Luas_BIG_km2",
        "Luas_Geometri_km2",
        "Longitude",
        "Latitude",
    ]
    df_final = (
        df_kerja.merge(df_spasial[kol_spasial_ambil], on=["Key_Kab", "Key_Prov"], how="inner")
        .drop(columns=["Key_Kab", "Key_Prov"])
        .reset_index(drop=True)
    )

    # Deteksi nilai kosong / gagal parse khusus pada variabel V1..Vp (X1..Xp)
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
        hasil_val["errors"].append(
            f"Variabel bervariansi nol: {', '.join(var_nol)}."
        )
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
                "Matriks jarak dan ketetanggaan spasial akan dihitung berdasarkan koordinat seluruh wilayah input."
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
    """Tahap 2 (atau Mandiri): Klasterisasi Spasial LFGWC hingga konvergen."""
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

    # Batasi latar belakang peta ke provinsi yang ada pada data input agar fokus pada wilayah diuji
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

    pdf.set_font("Times", "B", 15)
    pdf.set_text_color(15, 41, 74)
    pdf.multi_cell(0, 8, "PETUNJUK PENGGUNAAN & GLOSARIUM SISTEM", align="C")
    pdf.set_font("Times", "B", 12)
    pdf.multi_cell(0, 7, "Analisis Klaster Spasial LFGWC dan LFGWC-PSO-V", align="C")
    pdf.ln(4)

    def tambah_subjudul(teks):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Times", "B", 11)
        pdf.set_text_color(27, 54, 93)
        pdf.multi_cell(0, 6.5, teks)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Times", "", 10.5)

    def tambah_paragraf(teks):
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5.5, teks)
        pdf.ln(2)

    tambah_subjudul("1. Cakupan Wilayah dan Ketentuan Input Data")
    tambah_paragraf(
        "Aplikasi mendukung analisis untuk Kabupaten/Kota di Sulawesi maupun seluruh Indonesia "
        "(termasuk jumlah wilayah berapapun dan wilayah lintas pulau/berjauhan). "
        "Kolom wajib adalah 'Provinsi' dan 'Kab/Kota' serta variabel berpola V1 s.d. Vp (j = 1, 2, ..., p). "
        "Kolom lain di luar itu diperbolehkan ada pada file/spreadsheet, tetapi tidak diakses oleh analisis."
    )

    tambah_subjudul("2. Pembacaan Fleksibel & Validasi Otomatis")
    tambah_paragraf(
        "File CSV dan Excel (.xlsx) dibaca sebagai teks mentah terlebih dahulu lalu dikonversi secara fleksibel "
        "terhadap pemisah desimal/ribuan (titik maupun koma) tanpa mengubah dataset asli. "
        "Sebelum eksekusi, sistem memeriksa kecocokan nama wilayah dengan peta referensi, nilai kosong pada V1..Vp, "
        "varians nol, dan kelayakan parameter."
    )

    tambah_subjudul("3. Tahapan Analisis & Uji KMO")
    tambah_paragraf(
        "- Uji KMO (Kaiser-Meyer-Olkin) dan Bartlett's Test mengevaluasi kelayakan matriks korelasi antarvariabel "
        "(KMO >= 0,50 layak; VIF < 10 memenuhi asumsi non-multikolinearitas).\n"
        "- Mode LFGWC-PSO-V menjalankan optimasi PSO-V untuk pusat awal V^(0), lalu dilanjutkan iterasi LFGWC.\n"
        "- Mode LFGWC Saja menjalankan inisialisasi pusat awal dan iterasi spasial LFGWC secara langsung."
    )

    tambah_subjudul("4. Glosarium Singkat Parameter dan Indeks")
    glosarium = [
        ("c (Jumlah Klaster)", "Banyaknya kelompok klaster yang dibentuk; palet warna otomatis menyesuaikan jika c > 7."),
        ("m (Fuzzifier)", "Eksponen pembobot derajat keanggotaan fuzzy (m > 1, umumnya m = 2)."),
        ("beta & alpha", "Bobot pengaruh spasial (0 <= beta <= 1) dan bobot non-spasial (alpha = 1 - beta)."),
        ("d_thr", "Ambang batas jarak lokal (km) penentu ketetanggaan antarwilayah."),
        ("N_pop, delta, w, phi", "Parameter PSO-V: ukuran populasi, batas kecepatan, bobot inersia, dan koefisien kognitif/sosial."),
        ("IFV", "Index of Fuzzy Validity; nilai IFV yang lebih besar menunjukkan pemisahan & kekompakan klaster yang lebih baik."),
        ("PC, MPC, PE, XB", "Partition Coefficient, Modified PC, Partition Entropy, dan Xie-Beni Index."),
    ]
    for istilah, arti in glosarium:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Times", "B", 10)
        pdf.multi_cell(0, 5.2, f"- {istilah}:")
        pdf.set_x(pdf.l_margin + 4)
        pdf.set_font("Times", "", 10)
        pdf.multi_cell(0, 5.2, arti)
        pdf.ln(1.5)

    return bytes(pdf.output())
