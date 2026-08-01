# crop_validation_core.py
# ---------------------------------------------------------------------------
# Importable extraction of Chunk 8 (Multi-Region Crop Validation) generic engine
# PLUS the existing reference validators (CDL / AAFC / EUCROPMAP / CLMS).
#
# Purpose: let new reference validators (e.g. chunk8_refs_extra.py: MapBiomas,
# WorldCereal) reuse the EXACT same clip / reclassify / metrics / plot / export
# machinery WITHOUT running the interactive notebook (chunk1 blocks on an
# Earthdata login() prompt). Output format is therefore identical to US events.
#
# Source of truth: scripts/CROP_600M_pipeline_v2_val_new.ipynb, cell 11.
# Generated verbatim (auto-run tail stripped) + standalone imports prepended.
# ---------------------------------------------------------------------------
import os
import json
import requests
import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
from rasterio.warp import reproject, calculate_default_transform
import matplotlib
matplotlib.use("Agg")          # headless: no notebook display
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.patches as mpatches

# 13 native model classes (from chunk1 of the pipeline notebook)
CROP_CLASSES = {
    0: "Natural Vegetation", 1: "Forest", 2: "Corn", 3: "Soybeans",
    4: "Wetlands", 5: "Developed/Barren", 6: "Open Water", 7: "Winter Wheat",
    8: "Alfalfa", 9: "Fallow/Idle", 10: "Cotton", 11: "Sorghum", 12: "Other",
}
NUM_CLASSES = 13

# Make plt.show() a no-op so the (notebook-oriented) plot fns run headless.
plt.show = lambda *a, **k: None


# Chunk 8: Multi-Region Crop Validation
# Validates model predictions against reference crop classification datasets:
#   - US (CONUS):  USDA Cropland Data Layer (CDL) via CropScape API
#   - Canada:      AAFC Annual Crop Inventory via ArcGIS ImageServer REST
#   - Europe:      JRC EUCROPMAP via remote COG + CLMS Crop Types via WMS
#
# Auto-detects ALL overlapping regions from bounding box coordinates.
# Runs validation for EVERY dataset whose coverage overlaps the bbox.
# (e.g., a bbox on the US-Canada border runs both CDL and AAFC.)
# For Canada and Europe, runs TWO validation approaches per dataset:
#   - "merge":   ambiguous classes → Other (class 12)
#   - "exclude": ambiguous classes → 255 (excluded from metrics)

import re as _re
import xml.etree.ElementTree as ET
from pyproj import Transformer
from sklearn.metrics import (confusion_matrix, classification_report,
                              accuracy_score, cohen_kappa_score, f1_score)
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)


# ============================================================
# Region Detection
# ============================================================

def _extract_bbox_coords(bbox):
    """Extract (west, south, east, north) from bbox (GeoJSON dict or list)."""
    if isinstance(bbox, dict):
        coords = bbox["features"][0]["geometry"]["coordinates"][0]
        west = min(c[0] for c in coords)
        east = max(c[0] for c in coords)
        south = min(c[1] for c in coords)
        north = max(c[1] for c in coords)
    else:
        west, south, east, north = bbox
    return west, south, east, north


def detect_regions(bbox):
    """Detect ALL geographic regions that overlap with the bounding box.

    Uses the full bbox extent (not just centroid) to check overlap with each
    region's geographic bounds. Returns a list of all regions that have ANY
    overlap with the bbox, so validation runs for every applicable dataset.

    Returns: list of region strings, e.g. ['us', 'canada'] or ['europe'].
    Possible values: 'us', 'canada', 'europe'.
    Empty list if no region matches.
    """
    west, south, east, north = _extract_bbox_coords(bbox)

    regions = []

    # US CONUS: lat 24-50 N, lon 125-66 W
    if south <= 50.0 and north >= 24.0 and west <= -66.0 and east >= -125.0:
        regions.append('us')
    # Canada: lat 41-84 N, lon 141-52 W
    if south <= 84.0 and north >= 41.0 and west <= -52.0 and east >= -141.0:
        regions.append('canada')
    # Europe: lat 27-72 N, lon 32 W - 45 E
    if south <= 72.0 and north >= 27.0 and west <= 45.0 and east >= -32.0:
        regions.append('europe')

    return regions


def _get_validation_year(selected_dates):
    """Determine the validation year from the pipeline's selected dates."""
    mid_date_str = selected_dates[1]  # e.g., "2022185"
    return int(mid_date_str[:4])


# ============================================================
# CDL Class Mapping (US) — unchanged from original
# ============================================================

CDL_TO_MODEL_CLASS = {
    # Class 0: Natural Vegetation
    176: 0, 152: 0, 62: 0, 37: 0,
    # Class 1: Forest
    141: 1, 142: 1, 143: 1, 63: 1,
    # Class 2: Corn
    1: 2, 12: 2, 13: 2,
    # Class 3: Soybeans
    5: 3, 26: 3,
    # Class 4: Wetlands
    190: 4, 195: 4, 87: 4,
    # Class 5: Developed/Barren
    121: 5, 122: 5, 123: 5, 124: 5, 131: 5, 65: 5, 82: 5,
    # Class 6: Open Water
    111: 6, 112: 6, 83: 6,
    # Class 7: Winter Wheat
    24: 7,
    # Class 8: Alfalfa
    36: 8,
    # Class 9: Fallow/Idle
    61: 9,
    # Class 10: Cotton
    2: 10,
    # Class 11: Sorghum
    4: 11,
    # Class 12: Other
    3: 12, 6: 12, 10: 12, 11: 12, 14: 12,
    21: 12, 22: 12, 23: 12, 25: 12, 27: 12, 28: 12, 29: 12, 30: 12,
    31: 12, 32: 12, 33: 12, 34: 12, 35: 12, 38: 12, 39: 12,
    41: 12, 42: 12, 43: 12, 44: 12, 45: 12, 46: 12, 47: 12, 48: 12,
    49: 12, 50: 12, 51: 12, 52: 12, 53: 12, 54: 12, 55: 12, 56: 12,
    57: 12, 58: 12, 59: 12, 60: 12,
    66: 12, 67: 12, 68: 12, 69: 12, 70: 12, 71: 12, 72: 12, 74: 12,
    75: 12, 76: 12, 77: 12,
    204: 12, 205: 12, 206: 12, 207: 12, 208: 12, 209: 12, 210: 12,
    211: 12, 212: 12, 213: 12, 214: 12, 215: 12, 216: 12, 217: 12,
    218: 12, 219: 12, 220: 12, 221: 12, 222: 12, 223: 12, 224: 12,
    225: 12, 226: 12, 227: 12, 228: 12, 229: 12, 230: 12, 231: 12,
    232: 12, 233: 12, 234: 12, 235: 12, 236: 12, 237: 12, 238: 12,
    239: 12, 240: 12, 241: 12, 242: 12, 243: 12, 244: 12, 245: 12,
    246: 12, 247: 12, 248: 12, 249: 12, 250: 12, 254: 12,
}
CDL_NODATA_VALUES = {0, 81, 88}


# ============================================================
# AAFC Class Mapping (Canada)
# ============================================================
# Reference: Agriculture and Agri-Food Canada Annual Crop Inventory
# 72 classes, 30m resolution, EPSG:3978, years 2009-2024
# Source: https://open.canada.ca/data/en/dataset/ba2645d5-4458-414d-b196-6303ac06c1c9

# MERGE approach: ambiguous crop classes → Other (class 12)
AAFC_TO_MODEL_CLASS_MERGE = {
    # 0: Natural Vegetation
    110: 0,   # Grassland
    122: 0,   # Pasture/Forages
    # 1: Forest
    200: 1, 210: 1, 220: 1, 230: 1,  # Forest, Coniferous, Broadleaf, Mixedwood
    # 2: Corn
    147: 2,   # Corn for Grain
    # 3: Soybeans
    158: 3,   # Soybeans
    # 4: Wetlands
    80: 4, 85: 4,  # Wetland, Peatland
    # 5: Developed/Barren
    30: 5, 34: 5, 35: 5,  # Exposed/Barren, Urban/Developed, Greenhouses
    # 6: Open Water
    20: 6,    # Water
    # 7: Winter Wheat
    145: 7,   # Winter Wheat
    # 8: Alfalfa — no direct AAFC code (Pasture/Forages is too broad)
    # 9: Fallow/Idle
    131: 9,   # Fallow
    # 10: Cotton — not grown in Canada
    # 11: Sorghum
    142: 11,  # Sorghum
    # 12: Other — all remaining crop classes
    132: 12,  # Cereals (general)
    133: 12,  # Barley
    134: 12,  # Other Grains
    135: 12,  # Millet
    136: 12,  # Oats
    137: 12,  # Rye
    138: 12,  # Spelt
    139: 12,  # Triticale
    140: 12,  # Wheat (general)
    141: 12,  # Switchgrass
    143: 12,  # Quinoa
    146: 12,  # Spring Wheat
    148: 12,  # Tobacco
    149: 12,  # Ginseng
    150: 12,  # Oilseeds (general)
    151: 12,  # Borage
    152: 12,  # Camelina
    153: 12,  # Canola/Rapeseed
    154: 12,  # Flaxseed
    155: 12,  # Mustard
    156: 12,  # Safflower
    157: 12,  # Sunflower
    159: 12,  # Other Oilseeds
    160: 12,  # Pulses (general)
    161: 12,  # Other Pulses
    162: 12,  # Peas
    163: 12,  # Chickpeas
    167: 12,  # Beans
    168: 12,  # Fababeans
    174: 12,  # Lentils
    175: 12,  # Vegetables (general)
    176: 12,  # Tomatoes
    177: 12,  # Potatoes
    178: 12,  # Sugarbeets
    179: 12,  # Other Vegetables
    180: 12,  # Fruits
    181: 12,  # Berries
    182: 12,  # Blueberry
    183: 12,  # Cranberry
    185: 12,  # Other Berries
    188: 12,  # Orchards
    189: 12,  # Other Fruits
    190: 12,  # Vineyards
    191: 12,  # Hops
    192: 12,  # Sod
    193: 12,  # Herbs
    194: 12,  # Nursery
    195: 12,  # Buckwheat
    196: 12,  # Canaryseed
    197: 12,  # Hemp
    198: 12,  # Vetch
    199: 12,  # Other Crops
}

# EXCLUDE approach: only direct, unambiguous mappings
AAFC_TO_MODEL_CLASS_EXCLUDE = {
    110: 0, 122: 0,                    # Natural Vegetation
    200: 1, 210: 1, 220: 1, 230: 1,   # Forest
    147: 2,                             # Corn
    158: 3,                             # Soybeans
    80: 4, 85: 4,                       # Wetlands
    30: 5, 34: 5, 35: 5,               # Developed/Barren
    20: 6,                              # Open Water
    145: 7,                             # Winter Wheat
    131: 9,                             # Fallow/Idle
    142: 11,                            # Sorghum
    # NO Alfalfa (8), Cotton (10), or Other (12) — all crop codes excluded
}

AAFC_NODATA_VALUES = {0, 10, 50, 60, 120, 121, 130}
# 0=background, 10=Cloud, 50=Shrubland, 60=Fire/Burnt,
# 120=Agriculture(undifferentiated), 121=Cropland(undifferentiated), 130=Too Wet


# ============================================================
# EUCROPMAP Class Mapping (Europe)
# ============================================================
# Reference: JRC EU Crop Map (EUCROPMAP)
# 25 classes (19 crop + 6 land cover), 10m resolution, EPSG:3035
# Available years: 2018, 2022
# Source: https://data.jrc.ec.europa.eu/collection/id-00346

# MERGE approach: ambiguous crop classes → Other (class 12)
EUCROPMAP_TO_MODEL_CLASS_MERGE = {
    # 0: Natural Vegetation
    500: 0,   # Grasslands
    # 1: Forest
    300: 1,   # Woodland and Shrubland
    # 2: Corn
    216: 2,   # Maize
    # 3: Soybeans
    233: 3,   # Soya
    # 4: Wetlands
    800: 4,   # Wetlands
    # 5: Developed/Barren
    100: 5,   # Artificial surfaces
    600: 5,   # Bare land / lichens / moss
    # 6: Open Water
    700: 6,   # Water
    # 7: Winter Wheat (most European wheat is winter-sown)
    211: 7,   # Common wheat
    212: 7,   # Durum wheat
    # 8: Alfalfa (approximate — Fodder crops is closest proxy)
    250: 8,   # Fodder crops (cereals and leguminous)
    # 9: Fallow/Idle
    290: 9,   # Bare arable land
    # 10: Cotton — not separated in EUCROPMAP
    # 11: Sorghum (approximate — Other cereals is closest proxy)
    219: 11,  # Other cereals
    # 12: Other — all remaining crop classes
    213: 12,  # Barley
    214: 12,  # Rye
    215: 12,  # Oats
    217: 12,  # Rice
    218: 12,  # Triticale
    221: 12,  # Potatoes
    222: 12,  # Sugar beet
    223: 12,  # Other root crops
    230: 12,  # Other non-permanent industrial crops
    231: 12,  # Sunflower
    232: 12,  # Rapeseed and turnip rapeseed
    240: 12,  # Dry pulses
}

# EXCLUDE approach: only direct, unambiguous mappings
EUCROPMAP_TO_MODEL_CLASS_EXCLUDE = {
    500: 0,                     # Grasslands → Natural Vegetation
    300: 1,                     # Woodland/Shrubland → Forest
    216: 2,                     # Maize → Corn
    233: 3,                     # Soya → Soybeans
    800: 4,                     # Wetlands
    100: 5, 600: 5,             # Artificial + Bare land → Developed/Barren
    700: 6,                     # Water → Open Water
    211: 7, 212: 7,             # Common/Durum wheat → Winter Wheat
    290: 9,                     # Bare arable land → Fallow/Idle
    # NO Alfalfa (250=Fodder is too broad), Cotton, Sorghum (219=Other cereals too broad)
    # NO Other (12) — Barley, Rapeseed, Sunflower, etc. all excluded
}

EUCROPMAP_NODATA_VALUES = {0}


# ============================================================
# CLMS Crop Types Class Mapping (Europe)
# ============================================================
# Reference: Copernicus Land Monitoring Service (CLMS)
#   High Resolution Layer Croplands — Crop Types
# 19 crop classes + No Cropland + Outside area
# 10m resolution, EPSG:3035, annual from 2017
# Source: https://land.copernicus.eu/en/products/high-resolution-layer-croplands
# WMS Layer: HRL_CPL:CTY_S{year}
#
# NOTE: WMS GetMap returns palette indices (0-20). The download
# function converts these to original raster values automatically.
#
# CLMS only classifies CROPLAND areas. "No Cropland" (value 0)
# includes forest, water, urban, etc. and cannot be mapped to a
# single Prithvi class — excluded from comparison. Validation
# evaluates crop-type accuracy within confirmed cropland only.

# Palette index → original raster value conversion table
CLMS_CT_PALETTE_TO_VALUE = {
    0: 0,       # No Cropland
    1: 1110,    # Wheat
    2: 1120,    # Barley
    3: 1130,    # Maize
    4: 1140,    # Rice
    5: 1150,    # Other Cereals
    6: 1210,    # Fresh Vegetables
    7: 1220,    # Dry Pulses
    8: 1310,    # Potatoes
    9: 1320,    # Sugar Beet
    10: 1410,   # Sunflower
    11: 1420,   # Soybeans
    12: 1430,   # Rapeseed
    13: 1440,   # Flax cotton and hemp
    14: 2100,   # Grapes
    15: 2200,   # Olives
    16: 2310,   # Fruits
    17: 2320,   # Nuts
    18: 3100,   # Unclassified arable crop
    19: 3200,   # Unclassified permanent crop
    20: 65535,  # Outside area
}

# CLMS Crop Type Names (for diagnostics)
CLMS_CT_NAMES = {
    0: 'No Cropland', 1110: 'Wheat', 1120: 'Barley', 1130: 'Maize',
    1140: 'Rice', 1150: 'Other Cereals', 1210: 'Fresh Vegetables',
    1220: 'Dry Pulses', 1310: 'Potatoes', 1320: 'Sugar Beet',
    1410: 'Sunflower', 1420: 'Soybeans', 1430: 'Rapeseed',
    1440: 'Flax/Cotton/Hemp', 2100: 'Grapes', 2200: 'Olives',
    2310: 'Fruits', 2320: 'Nuts', 3100: 'Unclassified Arable',
    3200: 'Unclassified Permanent', 65535: 'Outside Area',
}

# MERGE approach: direct matches + ambiguous crops → Other (12)
CLMS_CT_TO_MODEL_CLASS_MERGE = {
    # Direct matches:
    1110: 7,    # Wheat → Winter Wheat
    1130: 2,    # Maize → Corn
    1420: 3,    # Soybeans → Soybeans
    # Ambiguous crop classes → Other:
    1120: 12,   # Barley → Other
    1140: 12,   # Rice → Other
    1150: 12,   # Other Cereals → Other
    1210: 12,   # Fresh Vegetables → Other
    1220: 12,   # Dry Pulses → Other
    1310: 12,   # Potatoes → Other
    1320: 12,   # Sugar Beet → Other
    1410: 12,   # Sunflower → Other
    1430: 12,   # Rapeseed → Other
    1440: 12,   # Flax cotton hemp → Other
    2100: 12,   # Grapes → Other
    2200: 12,   # Olives → Other
    2310: 12,   # Fruits → Other
    2320: 12,   # Nuts → Other
    3100: 12,   # Unclassified arable → Other
    3200: 12,   # Unclassified permanent → Other
}

# EXCLUDE approach: only direct, unambiguous mappings
CLMS_CT_TO_MODEL_CLASS_EXCLUDE = {
    1110: 7,    # Wheat → Winter Wheat
    1130: 2,    # Maize → Corn
    1420: 3,    # Soybeans → Soybeans
    # ALL other crop classes excluded from evaluation
}

# Nodata: "No Cropland" (ambiguous non-crop) + "Outside area"
CLMS_CT_NODATA_VALUES = {0, 65535}


# ============================================================
# CDL Download Functions (unchanged)
# ============================================================

def _bbox_to_albers(bbox):
    """Convert bbox from EPSG:4326 to Albers Equal-Area Conic (CDL native CRS).

    Transforms ALL 4 corners (not just SW/NE) to handle projection distortion.
    A rectangle in EPSG:4326 is a curved quadrilateral in Albers, so using
    only 2 corners can produce a bbox that's too small at the edges.
    Adds a 300m (~10 pixel) buffer for safety.
    """
    west, south, east, north = _extract_bbox_coords(bbox)
    albers_crs = ("+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 "
                  "+x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs")
    transformer = Transformer.from_crs("EPSG:4326", albers_crs, always_xy=True)
    corners_4326 = [
        (west, south), (east, south),  # SW, SE
        (east, north), (west, north),  # NE, NW
    ]
    corners_albers = [transformer.transform(lon, lat) for lon, lat in corners_4326]
    x_min = min(c[0] for c in corners_albers) - 300  # ~10 pixel buffer
    x_max = max(c[0] for c in corners_albers) + 300
    y_min = min(c[1] for c in corners_albers) - 300
    y_max = max(c[1] for c in corners_albers) + 300
    return x_min, y_min, x_max, y_max, west, south, east, north


def _download_cdl_cropscape(bbox, year, cdl_path):
    """Try downloading CDL via CropScape API (works for years loaded into CropScape)."""
    x_min, y_min, x_max, y_max, _, _, _, _ = _bbox_to_albers(bbox)
    bbox_str = f"{x_min:.0f},{y_min:.0f},{x_max:.0f},{y_max:.0f}"

    api_url = (f"https://nassgeodata.gmu.edu/axis2/services/CDLService/"
               f"GetCDLFile?year={year}&bbox={bbox_str}")
    print(f"  [CropScape] API request: year={year}, bbox(Albers)={bbox_str}")

    resp = requests.get(api_url, timeout=120, verify=False)
    resp.raise_for_status()
    match = _re.search(r'<returnURL>(.*?)</returnURL>', resp.text)
    if not match:
        if "error" in resp.text.lower() or "fault" in resp.text.lower():
            raise RuntimeError(f"CropScape: year {year} not available")
        raise RuntimeError(f"CropScape: unexpected response: {resp.text[:300]}")

    tif_url = match.group(1)
    print(f"  [CropScape] TIF URL: {tif_url}")
    print(f"  [CropScape] Downloading TIF...", end='', flush=True)
    tif_resp = requests.get(tif_url, timeout=300, verify=False)
    tif_resp.raise_for_status()

    with open(cdl_path, 'wb') as f:
        f.write(tif_resp.content)
    size_mb = len(tif_resp.content) / (1024 * 1024)
    print(f" OK ({size_mb:.1f} MB)")
    return True


def _download_cdl_nass_national(bbox, year, cdl_path):
    """Fallback: read CDL from NASS national ZIP via remote windowed read.

    NASS publishes national CDL files at:
      https://www.nass.usda.gov/Research_and_Science/Cropland/Release/datasets/
    The 30m version is ~1.9 GB as ZIP; we use /vsizip/vsicurl/ to read only
    the bbox window without downloading the entire file.
    """
    from rasterio.windows import from_bounds

    nass_base = "https://www.nass.usda.gov/Research_and_Science/Cropland/Release/datasets"

    # Try 30m first (available for all years, consistent with historical CDL)
    # then 10m (available from 2024+)
    candidates = [
        (f"{nass_base}/{year}_30m_cdls.zip", f"{year}_30m_cdls.tif", "30m"),
        (f"{nass_base}/{year}_10m_cdls.zip", f"{year}_10m_cdls.tif", "10m"),
    ]

    x_min, y_min, x_max, y_max, _, _, _, _ = _bbox_to_albers(bbox)

    for zip_url, tif_name, res_label in candidates:
        vsi_path = f"/vsizip/vsicurl/{zip_url}/{tif_name}"
        print(f"  [NASS] Trying {res_label} national CDL: {tif_name}")
        print(f"  [NASS] Remote path: /vsizip/vsicurl/.../{tif_name}")

        try:
            with rasterio.open(vsi_path) as src:
                print(f"  [NASS] Opened: {src.width}x{src.height}, CRS={src.crs}, "
                      f"dtype={src.dtypes[0]}")

                window_raw = from_bounds(x_min, y_min, x_max, y_max, src.transform)
                window = rasterio.windows.Window(
                    int(np.floor(window_raw.col_off)) - 2,
                    int(np.floor(window_raw.row_off)) - 2,
                    int(np.ceil(window_raw.width)) + 4,
                    int(np.ceil(window_raw.height)) + 4,
                )
                print(f"  [NASS] Reading window: col={window.col_off}, row={window.row_off}, "
                      f"w={window.width}, h={window.height}")
                print(f"  [NASS] Downloading bbox region only (not full national file)...",
                      end='', flush=True)

                data = src.read(1, window=window)
                win_transform = src.window_transform(window)

                meta = src.meta.copy()
                meta.update({
                    'width': data.shape[1],
                    'height': data.shape[0],
                    'transform': win_transform,
                    'count': 1,
                })

            with rasterio.open(cdl_path, 'w', **meta) as dst:
                dst.write(data[np.newaxis, :, :])

            size_mb = os.path.getsize(cdl_path) / (1024 * 1024)
            print(f" OK ({size_mb:.1f} MB)")
            print(f"  [NASS] Saved: {cdl_path}")
            print(f"  [NASS] Shape: {data.shape}, resolution: {res_label}")
            return True

        except Exception as e:
            print(f" FAILED")
            print(f"  [NASS] {res_label} not available or error: {e}")
            continue

    return False


def download_cdl(bbox, year, output_dir):
    """Download CDL raster for a given bbox and year.

    Strategy:
      1. Try CropScape API (fast, bbox-clipped, works for 2008-2024+)
      2. If CropScape fails, try NASS national file via remote windowed read
         (handles newly released years not yet on CropScape)
    """
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)
    cdl_path = os.path.join(val_dir, f"CDL_{year}.tif")

    if os.path.exists(cdl_path):
        print(f"  CDL {year} already downloaded: {cdl_path}")
        return cdl_path

    # --- Method 1: CropScape API ---
    print(f"  Downloading CDL {year}...")
    try:
        if _download_cdl_cropscape(bbox, year, cdl_path):
            with rasterio.open(cdl_path) as src:
                print(f"  CDL raster: {src.width}x{src.height}, CRS={src.crs}, "
                      f"dtype={src.dtypes[0]}, bounds={tuple(round(b,2) for b in src.bounds)}")
            return cdl_path
    except Exception as e:
        print(f"  [CropScape] Failed: {e}")
        print(f"  Trying NASS national CDL fallback...")

    # --- Method 2: NASS national file (remote windowed read) ---
    try:
        if _download_cdl_nass_national(bbox, year, cdl_path):
            with rasterio.open(cdl_path) as src:
                print(f"  CDL raster: {src.width}x{src.height}, CRS={src.crs}, "
                      f"dtype={src.dtypes[0]}, bounds={tuple(round(b,2) for b in src.bounds)}")
            return cdl_path
    except Exception as e:
        print(f"  [NASS] Fallback failed: {e}")

    print(f"\n  \u26a0 CDL data not available for {year} from any source.")
    print(f"    CropScape: typically 2008-2024")
    print(f"    NASS national: check https://www.nass.usda.gov/Research_and_Science/Cropland/Release/")
    return None


# ============================================================
# AAFC Download Function (Canada)
# ============================================================

def download_aafc(bbox, year, output_dir):
    """Download AAFC Annual Crop Inventory from ArcGIS ImageServer REST API.

    No authentication required. Returns GeoTIFF with classification codes.
    Available years: 2009-2024, 30m resolution.
    """
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)
    aafc_path = os.path.join(val_dir, f"AAFC_{year}.tif")

    if os.path.exists(aafc_path):
        print(f"  AAFC {year} already downloaded: {aafc_path}")
        return aafc_path

    west, south, east, north = _extract_bbox_coords(bbox)

    base_url = (f"https://agriculture.canada.ca/imagery-images/rest/services/"
                f"annual_crop_inventory/{year}/ImageServer/exportImage")

    params = {
        'f': 'image',
        'bbox': f'{west},{south},{east},{north}',
        'bboxSR': '4326',
        'imageSR': '4326',
        'format': 'tiff',
        'interpolation': 'RSP_NearestNeighbor',
    }

    print(f"  Downloading AAFC Annual Crop Inventory {year}...")
    print(f"  API: agriculture.canada.ca ImageServer REST")
    print(f"  bbox(4326): {west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}")

    try:
        resp = requests.get(base_url, params=params, timeout=300, verify=True)
        resp.raise_for_status()

        content_type = resp.headers.get('Content-Type', '')
        if 'json' in content_type or 'html' in content_type:
            print(f"  \u26a0 AAFC API returned non-image response for {year}.")
            print(f"    Content-Type: {content_type}")
            if len(resp.text) < 500:
                print(f"    Response: {resp.text}")
            print(f"    AAFC data may not be available for {year} (available: 2009-2024).")
            return None

        with open(aafc_path, 'wb') as f:
            f.write(resp.content)

        size_mb = len(resp.content) / (1024 * 1024)
        print(f"  Downloaded: {size_mb:.1f} MB")

        with rasterio.open(aafc_path) as src:
            print(f"  AAFC raster: {src.width}x{src.height}, CRS={src.crs}, "
                  f"dtype={src.dtypes[0]}")
        return aafc_path

    except requests.exceptions.Timeout:
        print(f"  \u26a0 AAFC API timed out. Try again later.")
        return None
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            print(f"  \u26a0 AAFC data NOT AVAILABLE for year {year}.")
            print(f"    Available years: 2009-2024.")
        else:
            print(f"  \u26a0 HTTP error downloading AAFC: {e}")
        return None
    except Exception as e:
        print(f"  \u26a0 Error downloading AAFC: {e}")
        return None


# ============================================================
# EUCROPMAP Download Function (Europe)
# ============================================================

def download_eucropmap(bbox, year, output_dir):
    """Download EUCROPMAP data from JRC FTP via rasterio vsicurl (remote windowed read).

    No authentication required. Only the bbox window is fetched (not the full EU raster).
    Available years: 2018, 2022. Snaps to nearest if year differs.
    10m resolution, EPSG:3035.
    """
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)

    # Snap to nearest available year
    available_years = [2018, 2022]
    actual_year = min(available_years, key=lambda y: abs(y - year))
    if actual_year != year:
        print(f"  Note: EUCROPMAP not available for {year}. Using {actual_year} instead.")

    yy = str(actual_year)[2:]
    eucrop_path = os.path.join(val_dir, f"EUCROPMAP_{actual_year}.tif")

    if os.path.exists(eucrop_path):
        print(f"  EUCROPMAP {actual_year} already downloaded: {eucrop_path}")
        return eucrop_path, actual_year

    remote_url = (f"/vsicurl/https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/"
                  f"EUCROPMAP/{actual_year}/EU_CropMap_{yy}_v1_stratum_EU27-HR.tif")

    west, south, east, north = _extract_bbox_coords(bbox)

    print(f"  Reading EUCROPMAP {actual_year} from JRC FTP (remote windowed read)...")
    print(f"  This may take a minute for large areas at 10m resolution.")
    print(f"  bbox(4326): {west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}")

    try:
        from rasterio.windows import from_bounds

        with rasterio.open(remote_url) as src:
            # Transform ALL 4 bbox corners from EPSG:4326 to EPSG:3035.
            # A rectangle in EPSG:4326 is a skewed quadrilateral in EPSG:3035,
            # so using only 2 corners (SW,NE) can miss data at the edges.
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            corners_4326 = [
                (west, south), (east, south),  # SW, SE
                (east, north), (west, north),  # NE, NW
            ]
            corners_proj = [transformer.transform(lon, lat) for lon, lat in corners_4326]
            x_min = min(c[0] for c in corners_proj)
            x_max = max(c[0] for c in corners_proj)
            y_min = min(c[1] for c in corners_proj)
            y_max = max(c[1] for c in corners_proj)

            window_raw = from_bounds(x_min, y_min, x_max, y_max, src.transform)
            # Round outward to integer pixel boundaries + 2px buffer for safety
            window = rasterio.windows.Window(
                int(np.floor(window_raw.col_off)) - 2,
                int(np.floor(window_raw.row_off)) - 2,
                int(np.ceil(window_raw.width)) + 4,
                int(np.ceil(window_raw.height)) + 4,
            )
            print(f"  Window: col={window.col_off}, row={window.row_off}, "
                  f"w={window.width}, h={window.height}")

            data = src.read(1, window=window)
            win_transform = src.window_transform(window)

            meta = src.meta.copy()
            meta.update({
                'width': data.shape[1],
                'height': data.shape[0],
                'transform': win_transform,
                'count': 1,
            })

        with rasterio.open(eucrop_path, 'w', **meta) as dst:
            dst.write(data[np.newaxis, :, :])

        size_mb = os.path.getsize(eucrop_path) / (1024 * 1024)
        print(f"  Saved: {eucrop_path} ({size_mb:.1f} MB)")
        print(f"  Shape: {data.shape}, CRS: {meta['crs']}")
        return eucrop_path, actual_year

    except Exception as e:
        print(f"  \u26a0 Error reading EUCROPMAP: {e}")
        print(f"    This may be due to network issues or bbox outside EU27 coverage.")
        return None, actual_year


# ============================================================

# ============================================================
# CLMS Crop Types Download Function (Europe)
# ============================================================

def download_clms_croptype(bbox, year, output_dir):
    """Download CLMS Crop Types via WMS GetMap, pixel-aligned to prediction grid.

    Uses GeoServer WMS with image/geotiff format. Downloaded raster is
    pixel-aligned to the prediction grid to avoid client-side reprojection.
    Converts WMS palette indices to original raster values automatically.

    Available years: 2017-2023 (annual), 10m resolution, EPSG:3035.
    WMS endpoint: geoserver.vlcc.geoville.com
    Layer pattern: HRL_CPL:CTY_S{year}
    """
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)

    # Read prediction grid for pixel alignment
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    if not os.path.exists(pred_path):
        print(f"  ERROR: Prediction file not found: {pred_path}")
        return None, year

    with rasterio.open(pred_path) as src:
        pred_bounds = src.bounds
        pred_width = src.width
        pred_height = src.height
        pred_crs = src.crs
        pred_transform = src.transform

    # Snap to available year
    available_years = list(range(2017, 2024))
    actual_year = min(available_years, key=lambda y: abs(y - year))
    if actual_year != year:
        print(f"  Note: CLMS Crop Types not available for {year}. Using {actual_year}.")

    clms_path = os.path.join(val_dir, f"CLMS_CT_{actual_year}.tif")

    if os.path.exists(clms_path):
        print(f"  CLMS CT {actual_year} already downloaded: {clms_path}")
        return clms_path, actual_year

    west = pred_bounds.left
    south = pred_bounds.bottom
    east = pred_bounds.right
    north = pred_bounds.top

    layer_name = f"HRL_CPL:CTY_S{actual_year}"
    wms_url = "https://geoserver.vlcc.geoville.com/geoserver/HRL_CPL/ows"

    params = {
        'service': 'WMS',
        'version': '1.1.1',
        'request': 'GetMap',
        'layers': layer_name,
        'bbox': f'{west},{south},{east},{north}',
        'srs': 'EPSG:4326',
        'width': str(pred_width),
        'height': str(pred_height),
        'format': 'image/geotiff',
    }

    print(f"  Downloading CLMS Crop Types {actual_year} via WMS GetMap...")
    print(f"  Layer: {layer_name}")
    print(f"  Request size: {pred_width}x{pred_height} (pixel-aligned to prediction grid)")
    print(f"  bbox(4326): {west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}")

    try:
        resp = requests.get(wms_url, params=params, timeout=300, verify=True)
        resp.raise_for_status()

        content_type = resp.headers.get('Content-Type', '')
        if 'xml' in content_type or 'html' in content_type or 'json' in content_type:
            print(f"  \u26a0 WMS returned error response:")
            print(f"    Content-Type: {content_type}")
            print(f"    Response: {resp.text[:500]}")
            return None, actual_year

        # Save raw WMS response to temp file
        raw_path = clms_path + '.tmp'
        with open(raw_path, 'wb') as f:
            f.write(resp.content)

        # Read and process the WMS response
        with rasterio.open(raw_path) as src:
            n_bands = src.count

            if n_bands >= 3:
                os.remove(raw_path)
                print(f"  \u26a0 WMS returned {n_bands}-band RGB image (rendered).")
                print(f"    Cannot extract classification values from rendered image.")
                print(f"    Try downloading CLMS data manually from:")
                print(f"    https://land.copernicus.eu/en/products/high-resolution-layer-croplands")
                return None, actual_year

            data = src.read(1)

        # Detect palette indices vs raw values
        max_val = int(data.max())

        if max_val <= 20:
            # WMS returned palette indices -> convert to original raster values
            print(f"  Converting WMS palette indices (max={max_val}) to CLMS raster values...")
            lut_size = 21  # palette indices 0-20
            lut = np.zeros(lut_size, dtype=np.uint16)
            for idx, val in CLMS_CT_PALETTE_TO_VALUE.items():
                if idx < lut_size:
                    lut[idx] = val
            data = lut[np.clip(data, 0, lut_size - 1).astype(int)]
        elif max_val < 1000:
            print(f"  \u26a0 Unexpected pixel value range (max={max_val}).")
            print(f"    Expected palette indices (0-20) or raster codes (1110+).")
            print(f"    Proceeding with raw values, but class mapping may be incorrect.")
        else:
            print(f"  WMS returned original raster values (max={max_val}).")

        # Save as properly georeferenced uint16 GeoTIFF aligned to prediction grid
        out_meta = {
            'driver': 'GTiff',
            'dtype': 'uint16',
            'count': 1,
            'crs': pred_crs,
            'transform': pred_transform,
            'width': pred_width,
            'height': pred_height,
            'nodata': 65535,
        }

        # Ensure data matches expected dimensions
        if data.shape != (pred_height, pred_width):
            print(f"  \u26a0 Shape mismatch: WMS returned {data.shape}, "
                  f"expected ({pred_height}, {pred_width})")
            print(f"    Trimming/padding to match prediction grid...")
            new_data = np.full((pred_height, pred_width), 65535, dtype=np.uint16)
            h = min(data.shape[0], pred_height)
            w = min(data.shape[1], pred_width)
            new_data[:h, :w] = data[:h, :w]
            data = new_data

        with rasterio.open(clms_path, 'w', **out_meta) as dst:
            dst.write(data[np.newaxis, :, :].astype(np.uint16))

        # Clean up temp file
        if os.path.exists(raw_path):
            os.remove(raw_path)

        size_mb = os.path.getsize(clms_path) / (1024 * 1024)
        print(f"  Saved: {clms_path} ({size_mb:.1f} MB)")
        print(f"  Shape: {data.shape}, dtype: uint16")

        # Show value distribution
        valid_mask = (data != 65535)
        unique_vals, counts = np.unique(data[valid_mask], return_counts=True)
        print(f"\n  CLMS class distribution:")
        for v, c in sorted(zip(unique_vals, counts), key=lambda x: -x[1])[:15]:
            name = CLMS_CT_NAMES.get(int(v), f'Unknown({v})')
            print(f"    {name:<30} (code {v:<5}) {c:>10,} pixels")

        return clms_path, actual_year

    except requests.exceptions.Timeout:
        print(f"  \u26a0 WMS request timed out. Try again later.")
        return None, actual_year
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "unknown"
        print(f"  \u26a0 HTTP error downloading CLMS CT: {code}")
        if hasattr(e, 'response') and e.response is not None and e.response.status_code == 404:
            print(f"    Layer {layer_name} may not exist for year {actual_year}.")
        return None, actual_year
    except Exception as e:
        print(f"  \u26a0 Error downloading CLMS CT: {e}")
        raw_cleanup = clms_path + '.tmp'
        if os.path.exists(raw_cleanup):
            os.remove(raw_cleanup)
        return None, actual_year


# Generalized Helper Functions
# ============================================================

def clip_reference_to_prediction(ref_path, output_dir, year, dataset_name):
    """Clip and reproject any reference raster to match the prediction grid (EPSG:4326).

    Works for CDL (EPSG:5070), AAFC (EPSG:3978 or 4326), EUCROPMAP (EPSG:3035).
    Uses nearest-neighbor resampling to preserve categorical class values.
    """
    val_dir = os.path.join(output_dir, "validation")
    clipped_path = os.path.join(val_dir, f"{dataset_name}_{year}_clipped.tif")

    if os.path.exists(clipped_path):
        print(f"  Clipped {dataset_name} already exists: {clipped_path}")
        return clipped_path

    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    if not os.path.exists(pred_path):
        print(f"  ERROR: Prediction file not found: {pred_path}")
        return None

    print(f"  Reprojecting and clipping {dataset_name} to match prediction grid...")

    with rasterio.open(pred_path) as pred_src:
        pred_crs = pred_src.crs
        pred_transform = pred_src.transform
        pred_width = pred_src.width
        pred_height = pred_src.height
        pred_bounds = pred_src.bounds

    with rasterio.open(ref_path) as ref_src:
        ref_bounds = ref_src.bounds
        ref_crs = ref_src.crs

        # Spatial alignment diagnostics
        print(f"\n  --- Spatial Alignment Diagnostics ---")
        print(f"  Prediction  CRS: {pred_crs}")
        print(f"  Prediction  bounds (EPSG:4326): W={pred_bounds.left:.6f}, S={pred_bounds.bottom:.6f}, "
              f"E={pred_bounds.right:.6f}, N={pred_bounds.top:.6f}")
        print(f"  Prediction  size: {pred_width}x{pred_height}, pixel: "
              f"{abs(pred_transform.a):.6f}° x {abs(pred_transform.e):.6f}°")

        print(f"  Reference   CRS: {ref_crs}")
        print(f"  Reference   bounds (native): W={ref_bounds.left:.2f}, S={ref_bounds.bottom:.2f}, "
              f"E={ref_bounds.right:.2f}, N={ref_bounds.top:.2f}")

        # Transform reference bounds to EPSG:4326 for comparison
        if str(ref_crs) != str(pred_crs):
            t2geo = Transformer.from_crs(ref_crs, "EPSG:4326", always_xy=True)
            rw, rs = t2geo.transform(ref_bounds.left, ref_bounds.bottom)
            re, rn = t2geo.transform(ref_bounds.right, ref_bounds.top)
            print(f"  Reference   bounds (EPSG:4326): W={rw:.6f}, S={rs:.6f}, E={re:.6f}, N={rn:.6f}")
        print(f"  --- End Diagnostics ---\n")

        meta = ref_src.meta.copy()
        meta.update({
            'crs': pred_crs,
            'transform': pred_transform,
            'width': pred_width,
            'height': pred_height,
            'nodata': 0
        })

        ref_reprojected = np.zeros((1, pred_height, pred_width), dtype=meta['dtype'])

        reproject(
            source=rasterio.band(ref_src, 1),
            destination=ref_reprojected[0],
            src_transform=ref_src.transform,
            src_crs=ref_src.crs,
            dst_transform=pred_transform,
            dst_crs=pred_crs,
            resampling=rasterio.warp.Resampling.nearest
        )

    with rasterio.open(clipped_path, 'w', **meta) as dst:
        dst.write(ref_reprojected)

    print(f"  Clipped {dataset_name}: {pred_width}x{pred_height}, CRS={pred_crs}")
    return clipped_path


def reclassify_reference(ref_array, mapping_dict, nodata_values):
    """Reclassify a reference raster using the given mapping dictionary.

    Returns array with values 0-12 for mapped classes, 255 for unmapped/excluded.
    Handles EUCROPMAP codes up to 800+ via dynamic LUT sizing.
    """
    max_code = max(
        max(mapping_dict.keys()) if mapping_dict else 0,
        max(nodata_values) if nodata_values else 0,
        int(ref_array.max()) if ref_array.size > 0 else 0,
        255
    ) + 1

    lut = np.full(max_code, 255, dtype=np.uint8)
    for src_code, model_class in mapping_dict.items():
        if src_code < max_code:
            lut[src_code] = model_class
    for nd in nodata_values:
        if nd < max_code:
            lut[nd] = 255

    safe_arr = np.clip(ref_array, 0, max_code - 1).astype(int)
    return lut[safe_arr]


# Keep original CDL-specific wrappers for backward compatibility
def clip_cdl_to_bbox(cdl_path, bbox, output_dir, year):
    return clip_reference_to_prediction(cdl_path, output_dir, year, 'CDL')

def reclassify_cdl(cdl_array):
    return reclassify_reference(cdl_array, CDL_TO_MODEL_CLASS, CDL_NODATA_VALUES)


# ============================================================
# Validation Metrics (unchanged)
# ============================================================

def compute_validation_metrics(pred_array, ref_reclassed, mask_array=None):
    """Compute validation metrics between model predictions and reference.

    Only evaluates pixels where both reference and prediction have valid class (not 255).
    """
    valid = (ref_reclassed != 255) & (pred_array != 255)
    if mask_array is not None:
        valid &= (mask_array == 0)

    n_valid = int(np.sum(valid))
    n_total = int(pred_array.size)
    n_excluded_ref = int(np.sum((ref_reclassed == 255) & (pred_array != 255)))

    print(f"\n  Pixel counts:")
    print(f"    Total pixels:          {n_total:>12,}")
    print(f"    Valid for comparison:   {n_valid:>12,} ({n_valid/n_total*100:.1f}%)")
    print(f"    Excluded (unmapped):    {n_excluded_ref:>12,}")
    if mask_array is not None:
        n_masked = int(np.sum((mask_array != 0) & (ref_reclassed != 255)))
        print(f"    Excluded (cloud/shadow):{n_masked:>12,}")

    if n_valid == 0:
        print("  \u26a0 No valid pixels for comparison!")
        return None

    y_true = ref_reclassed[valid].flatten()
    y_pred = pred_array[valid].flatten()

    present_classes = sorted(set(np.unique(y_true)) | set(np.unique(y_pred)))
    class_names = [CROP_CLASSES.get(c, f"Class_{c}") for c in present_classes]

    oa = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    report = classification_report(
        y_true, y_pred, labels=present_classes,
        target_names=class_names, output_dict=True, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=present_classes)

    metrics = {
        'overall_accuracy': round(oa, 4),
        'kappa': round(kappa, 4),
        'f1_macro': round(f1_macro, 4),
        'f1_weighted': round(f1_weighted, 4),
        'n_valid_pixels': n_valid,
        'n_total_pixels': n_total,
        'n_excluded_ref_unmapped': n_excluded_ref,
        'present_classes': present_classes,
        'class_names': class_names,
        'per_class': {},
        'confusion_matrix': cm.tolist(),
    }

    for cls_idx, cls_name in zip(present_classes, class_names):
        r = report.get(cls_name, {})
        metrics['per_class'][cls_name] = {
            'class_id': int(cls_idx),
            'precision': round(r.get('precision', 0), 4),
            'recall': round(r.get('recall', 0), 4),
            'f1_score': round(r.get('f1-score', 0), 4),
            'support_ref': int(r.get('support', 0)),
            'predicted_count': int(np.sum(y_pred == cls_idx)),
        }

    return metrics


# ============================================================
# Parameterized Report / Plot / Export
# ============================================================

def print_validation_report(metrics, year, dataset_label="CDL", reference_name="USDA CDL"):
    """Print a formatted validation report."""
    _sep = "\u2500" * 75

    print("\n" + "=" * 75)
    print(f"  VALIDATION REPORT \u2014 {dataset_label} (Reference: {reference_name} {year})")
    print("=" * 75)

    print(f"\n  Overall Accuracy:    {metrics['overall_accuracy']:.4f}  ({metrics['overall_accuracy']*100:.2f}%)")
    print(f"  Cohen's Kappa:       {metrics['kappa']:.4f}")
    print(f"  F1 (macro):          {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):       {metrics['f1_weighted']:.4f}")
    print(f"  Valid pixels:        {metrics['n_valid_pixels']:,}")

    print(f"\n  {'Class':<25} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Ref_px':>10} {'Pred_px':>10}")
    print(f"  {_sep}")

    for cls_name in metrics['class_names']:
        pc = metrics['per_class'][cls_name]
        print(f"  {cls_name:<25} {pc['precision']:>7.4f} {pc['recall']:>7.4f} "
              f"{pc['f1_score']:>7.4f} {pc['support_ref']:>10,} {pc['predicted_count']:>10,}")

    print(f"  {_sep}")
    print(f"  {'OVERALL':<25} {'':>7} {'':>7} {metrics['f1_weighted']:>7.4f} "
          f"{metrics['n_valid_pixels']:>10,} {metrics['n_valid_pixels']:>10,}")
    print("=" * 75)


def print_top_misclassifications(metrics, top_n=15, reference_label='CDL'):
    """Print the top-N misclassification pairs ranked by pixel count.

    Extracts off-diagonal entries from the confusion matrix and ranks them
    by number of misclassified pixels. Shows: true class, predicted class,
    pixel count, and percentage of the true class that was misclassified.
    """
    cm = np.array(metrics['confusion_matrix'])
    names = metrics['class_names']
    present = metrics['present_classes']

    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm[i, j] > 0:
                row_total = cm[i].sum()
                pct_of_true = (cm[i, j] / row_total * 100) if row_total > 0 else 0
                pairs.append((names[i], names[j], int(cm[i, j]), pct_of_true))

    pairs.sort(key=lambda x: -x[2])
    top_pairs = pairs[:top_n]

    if not top_pairs:
        return

    print(f"\n  TOP {min(top_n, len(top_pairs))} MISCLASSIFICATION PAIRS ({reference_label})")
    print(f"  {'Rank':<5} {'True Class':<22} {'Predicted As':<22} {'Pixels':>12} {'% of True':>10}")
    print(f"  {'─' * 75}")
    for rank, (true_cls, pred_cls, count, pct) in enumerate(top_pairs, 1):
        print(f"  {rank:<5} {true_cls:<22} {pred_cls:<22} {count:>12,} {pct:>9.1f}%")
    print(f"  {'─' * 75}")

    # Summary insight
    if top_pairs:
        biggest = top_pairs[0]
        print(f"\n  Biggest confusion: {biggest[0]} -> {biggest[1]} "
              f"({biggest[2]:,} pixels, {biggest[3]:.1f}% of all {biggest[0]})")


def plot_spatial_agreement(pred_array, ref_reclassed, mask_array, output_dir, year,
                           dataset_name='cdl', approach=None, reference_label='CDL'):
    """Create a spatial agreement/disagreement map.

    Color-coded map showing:
      - Green:  correct predictions (agreement)
      - Red:    incorrect predictions (disagreement)
      - Gray:   excluded/nodata pixels
    Also creates a categorical error map showing the type of confusion
    for incorrect pixels (e.g., "Corn->Forest" colored distinctly).
    """
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)

    valid = (ref_reclassed != 255) & (pred_array != 255)
    if mask_array is not None:
        valid &= (mask_array == 0)

    # Build agreement map: 0=excluded, 1=correct, 2=incorrect
    agree_map = np.zeros_like(pred_array, dtype=np.uint8)
    agree_map[valid & (pred_array == ref_reclassed)] = 1  # correct
    agree_map[valid & (pred_array != ref_reclassed)] = 2  # incorrect

    n_correct = int(np.sum(agree_map == 1))
    n_incorrect = int(np.sum(agree_map == 2))
    n_excluded = int(np.sum(agree_map == 0))

    # Read prediction geotransform for lat/lon axes
    geo_extent = None
    map_aspect = 'auto'
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    try:
        with rasterio.open(pred_path) as src:
            b = src.bounds
            geo_extent = [b.left, b.right, b.bottom, b.top]
            center_lat = (b.bottom + b.top) / 2.0
            map_aspect = 1.0 / np.cos(np.radians(center_lat))
    except Exception:
        pass

    approach_str = f" ({approach})" if approach else ""

    # --- Figure: Agreement map + Top error types map ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # Panel 1: Agreement / Disagreement
    agree_cmap = colors.ListedColormap(['#d9d9d9', '#2ca02c', '#d62728'])  # gray, green, red
    agree_norm = colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], agree_cmap.N)

    ax1.imshow(agree_map, cmap=agree_cmap, norm=agree_norm, interpolation='nearest',
               extent=geo_extent, aspect=map_aspect)
    ax1.set_title(f'Spatial Agreement Map\n{reference_label}{approach_str} ({year})',
                  fontsize=12, fontweight='bold')
    if geo_extent:
        ax1.set_xlabel('Longitude', fontsize=9)
        ax1.set_ylabel('Latitude', fontsize=9)
        ax1.tick_params(labelsize=7)
    else:
        ax1.axis('off')

    agree_patches = [
        mpatches.Patch(color='#2ca02c', label=f'Correct ({n_correct:,} px, '
                       f'{n_correct/(n_correct+n_incorrect)*100:.1f}%)'),
        mpatches.Patch(color='#d62728', label=f'Incorrect ({n_incorrect:,} px, '
                       f'{n_incorrect/(n_correct+n_incorrect)*100:.1f}%)'),
        mpatches.Patch(color='#d9d9d9', label=f'Excluded ({n_excluded:,} px)'),
    ]
    ax1.legend(handles=agree_patches, loc='lower left', fontsize=9,
               framealpha=0.9)

    # Panel 2: Top error types (categorical map of most common confusions)
    incorrect_mask = (agree_map == 2)
    if np.any(incorrect_mask):
        # Encode error pairs as (true_class * 100 + pred_class)
        error_codes = ref_reclassed[incorrect_mask].astype(np.int32) * 100 + pred_array[incorrect_mask].astype(np.int32)
        unique_errors, error_counts = np.unique(error_codes, return_counts=True)

        # Get top 8 error types
        top_idx = np.argsort(-error_counts)[:8]
        top_error_codes = unique_errors[top_idx]
        top_error_counts = error_counts[top_idx]

        # Build categorical error map
        error_map = np.zeros_like(pred_array, dtype=np.uint8)  # 0 = not error / not top error
        error_labels = []
        error_colors = ['#e41a1c', '#377eb8', '#ff7f00', '#984ea3',
                        '#a65628', '#f781bf', '#999999', '#dede00']

        for k, (ecode, ecount) in enumerate(zip(top_error_codes, top_error_counts)):
            true_cls = int(ecode // 100)
            pred_cls = int(ecode % 100)
            true_name = CROP_CLASSES.get(true_cls, f'C{true_cls}')
            pred_name = CROP_CLASSES.get(pred_cls, f'C{pred_cls}')
            # Mark these pixels in the map
            pixel_mask = incorrect_mask & (ref_reclassed == true_cls) & (pred_array == pred_cls)
            error_map[pixel_mask] = k + 1
            error_labels.append(f'{true_name} \u2192 {pred_name} ({ecount:,})')

        # Display
        n_categories = len(error_labels)
        err_cmap = colors.ListedColormap(
            ['#f0f0f0'] + error_colors[:n_categories])  # 0=background + top errors
        err_norm = colors.BoundaryNorm(
            np.arange(-0.5, n_categories + 1.5, 1), err_cmap.N)

        ax2.imshow(error_map, cmap=err_cmap, norm=err_norm, interpolation='nearest',
                   extent=geo_extent, aspect=map_aspect)
        ax2.set_title(f'Top {n_categories} Error Types (spatial)\n'
                      f'{reference_label}{approach_str} ({year})',
                      fontsize=12, fontweight='bold')
        if geo_extent:
            ax2.set_xlabel('Longitude', fontsize=9)
            ax2.set_ylabel('Latitude', fontsize=9)
            ax2.tick_params(labelsize=7)
        else:
            ax2.axis('off')

        err_patches = [mpatches.Patch(color=error_colors[i], label=error_labels[i])
                       for i in range(n_categories)]
        err_patches.append(mpatches.Patch(color='#f0f0f0', label='Other errors / correct'))
        ax2.legend(handles=err_patches, loc='lower left', fontsize=7,
                   framealpha=0.9)
    else:
        ax2.text(0.5, 0.5, 'No errors found!', transform=ax2.transAxes,
                 ha='center', va='center', fontsize=14)
        ax2.axis('off')

    plt.tight_layout()

    suffix = f"_{approach}" if approach else ""
    out_path = os.path.join(val_dir, f'{dataset_name}_spatial_agreement{suffix}_{year}.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def plot_validation(metrics, pred_array, ref_reclassed, mask_array, output_dir, year,
                    dataset_name='cdl', approach=None, reference_label='CDL'):
    """Create validation visualizations: confusion matrix + side-by-side maps with lat/lon axes."""
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)

    present = metrics['present_classes']
    names = metrics['class_names']
    cm = np.array(metrics['confusion_matrix'])

    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm_norm / row_sums

    crop_cmap_colors = [
        '#a6d96a', '#1a9850', '#fee08b', '#fdae61', '#74add1',
        '#d73027', '#4575b4', '#f46d43', '#66c2a5', '#e6f598',
        '#fc8d59', '#d9ef8b', '#bababa',
    ]
    cmap_crop = colors.ListedColormap(crop_cmap_colors)
    bounds = np.arange(-0.5, 13.5, 1)
    norm_crop = colors.BoundaryNorm(bounds, cmap_crop.N)

    # Read prediction geotransform for lat/lon axes and proper aspect ratio
    geo_extent = None
    map_aspect = 'auto'
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    try:
        with rasterio.open(pred_path) as src:
            b = src.bounds
            geo_extent = [b.left, b.right, b.bottom, b.top]  # [W, E, S, N] for imshow extent
            # Calculate geographic aspect ratio: at high latitudes, 1° lon < 1° lat in km
            center_lat = (b.bottom + b.top) / 2.0
            map_aspect = 1.0 / np.cos(np.radians(center_lat))
    except Exception:
        pass

    approach_str = f" ({approach})" if approach else ""
    fig = plt.figure(figsize=(22, 9))

    # Panel 1: Confusion Matrix
    ax1 = fig.add_subplot(1, 3, 1)
    im = ax1.imshow(cm_norm, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    short_names = [n[:15] for n in names]
    ax1.set_xticks(range(len(names)))
    ax1.set_yticks(range(len(names)))
    ax1.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax1.set_yticklabels(short_names, fontsize=8)
    ax1.set_xlabel('Predicted (Model)', fontsize=10)
    ax1.set_ylabel(f'Reference ({reference_label})', fontsize=10)
    ax1.set_title(f'Normalized Confusion Matrix\nOA={metrics["overall_accuracy"]:.3f}, '
                  f'Kappa={metrics["kappa"]:.3f}', fontsize=11, fontweight='bold')

    for i in range(len(names)):
        for j in range(len(names)):
            val = cm_norm[i, j]
            if val > 0.005:
                color = 'white' if val > 0.5 else 'black'
                ax1.text(j, i, f'{val:.2f}', ha='center', va='center',
                         fontsize=6, color=color)
    plt.colorbar(im, ax=ax1, shrink=0.8, label='Proportion')

    # Panel 2: Model Prediction (with lat/lon axes, proper geographic aspect)
    ax2 = fig.add_subplot(1, 3, 2)
    pred_display = np.where(pred_array == 255, np.nan, pred_array.astype(float))
    ax2.imshow(pred_display, cmap=cmap_crop, norm=norm_crop, interpolation='nearest',
               extent=geo_extent, aspect=map_aspect)
    ax2.set_title('Model Prediction', fontsize=11, fontweight='bold')
    if geo_extent:
        ax2.set_xlabel('Longitude', fontsize=9)
        ax2.set_ylabel('Latitude', fontsize=9)
        ax2.tick_params(labelsize=7)
    else:
        ax2.axis('off')

    # Panel 3: Reference Map (with lat/lon axes, proper geographic aspect)
    ax3 = fig.add_subplot(1, 3, 3)
    ref_display = np.where(ref_reclassed == 255, np.nan, ref_reclassed.astype(float))
    ax3.imshow(ref_display, cmap=cmap_crop, norm=norm_crop, interpolation='nearest',
               extent=geo_extent, aspect=map_aspect)
    ax3.set_title(f'{reference_label} Reference ({year})', fontsize=11, fontweight='bold')
    if geo_extent:
        ax3.set_xlabel('Longitude', fontsize=9)
        ax3.set_ylabel('Latitude', fontsize=9)
        ax3.tick_params(labelsize=7)
    else:
        ax3.axis('off')

    patches = [mpatches.Patch(color=crop_cmap_colors[i], label=f"{i}: {CROP_CLASSES.get(i, '')}")
               for i in present]
    fig.legend(handles=patches, loc='lower center', ncol=min(7, len(present)),
               fontsize=8, bbox_to_anchor=(0.65, -0.02))

    plt.suptitle(f'{reference_label} Validation{approach_str} \u2014 {year}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if approach:
        filename = f'{dataset_name}_validation_{approach}_{year}.png'
    else:
        filename = f'{dataset_name}_validation_{year}.png'
    out_path = os.path.join(val_dir, filename)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def export_validation_results(metrics, output_dir, year,
                               dataset_name='cdl', approach=None,
                               reference_label='USDA CDL'):
    """Export validation metrics to JSON and CSV."""
    val_dir = os.path.join(output_dir, "validation")

    # Build filename suffix
    suffix = f"_{approach}" if approach else ""

    # JSON
    json_path = os.path.join(val_dir, f'{dataset_name}_validation_metrics{suffix}_{year}.json')
    json_out = {k: v for k, v in metrics.items() if k != 'confusion_matrix'}
    json_out['reference_dataset'] = reference_label
    json_out['reference_year'] = year
    if approach:
        json_out['approach'] = approach
        if approach == 'merge':
            json_out['approach_description'] = 'Ambiguous crop classes mapped to Other (class 12)'
        else:
            json_out['approach_description'] = 'Ambiguous crop classes excluded from metrics (255)'

    def _json_safe(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, dict): return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)): return [_json_safe(v) for v in obj]
        return obj

    with open(json_path, 'w') as f:
        json.dump(_json_safe(json_out), f, indent=2)

    # Per-class CSV
    csv_path = os.path.join(val_dir, f'{dataset_name}_validation_per_class{suffix}_{year}.csv')
    rows = []
    for cls_name, pc in metrics['per_class'].items():
        rows.append({
            'class_id': pc['class_id'],
            'class_name': cls_name,
            'precision': pc['precision'],
            'recall': pc['recall'],
            'f1_score': pc['f1_score'],
            'ref_pixels': pc['support_ref'],
            'predicted_pixels': pc['predicted_count'],
        })
    pd.DataFrame(rows).sort_values('class_id').to_csv(csv_path, index=False)

    # Confusion matrix CSV
    cm_path = os.path.join(val_dir, f'{dataset_name}_confusion_matrix{suffix}_{year}.csv')
    cm_df = pd.DataFrame(
        metrics['confusion_matrix'],
        index=[f"Ref:{n}" for n in metrics['class_names']],
        columns=[f"Pred:{n}" for n in metrics['class_names']]
    )
    cm_df.to_csv(cm_path)

    print(f"  Exported: {os.path.basename(json_path)}, "
          f"{os.path.basename(csv_path)}, {os.path.basename(cm_path)}")
    return json_path, csv_path, cm_path


# ============================================================
# Dataset-Specific Validation Runners
# ============================================================

def run_cdl_validation(results, bbox, output_dir):
    """Run CDL validation (US CONUS). Single approach (all CDL crops are mapped)."""
    print("\n" + "=" * 75)
    print("  VALIDATION: USDA Cropland Data Layer (CDL)")
    print("  Region: Continental US (CONUS)")
    print("=" * 75)

    sel_dates = results['selected_dates']
    year = _get_validation_year(sel_dates)
    print(f"\n  Pipeline year (from mid-season date): {year}")
    print(f"  Selected dates: {sel_dates}")

    # Download
    print(f"\n--- Step 1: Download CDL {year} ---")
    cdl_path = download_cdl(bbox, year, output_dir)
    if cdl_path is None:
        print(f"\n  \u26a0 CDL validation skipped \u2014 data not available for {year}.")
        return None

    # Clip/reproject
    print(f"\n--- Step 2: Clip & Reproject CDL ---")
    clipped_path = clip_reference_to_prediction(cdl_path, output_dir, year, 'CDL')
    if clipped_path is None:
        return None

    # Load arrays
    print(f"\n--- Step 3: Load & Reclassify ---")
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")

    with rasterio.open(pred_path) as src:
        pred_array = src.read(1)
    with rasterio.open(clipped_path) as src:
        cdl_raw = src.read(1)
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            mask_array = src.read(1)

    print(f"  Prediction shape: {pred_array.shape}")
    print(f"  CDL raw shape:    {cdl_raw.shape}")

    cdl_reclassed = reclassify_cdl(cdl_raw)

    unique_ref, counts_ref = np.unique(cdl_reclassed[cdl_reclassed != 255], return_counts=True)
    print(f"\n  CDL reclassified class distribution:")
    for uc, cc in sorted(zip(unique_ref, counts_ref), key=lambda x: -x[1]):
        print(f"    {CROP_CLASSES.get(uc, f'C{uc}'):<25} {cc:>10,} pixels")
    print(f"    {'(Excluded/unmapped)':<25} {int(np.sum(cdl_reclassed == 255)):>10,} pixels")

    # Metrics
    print(f"\n--- Step 4: Compute Validation Metrics ---")
    metrics = compute_validation_metrics(pred_array, cdl_reclassed, mask_array)
    if metrics is None:
        return None

    print_validation_report(metrics, year, dataset_label="CDL", reference_name="USDA CDL")
    print_top_misclassifications(metrics, top_n=15, reference_label="CDL")

    print(f"\n--- Step 5: Visualization ---")
    plot_validation(metrics, pred_array, cdl_reclassed, mask_array, output_dir, year,
                    dataset_name='cdl', reference_label='CDL')
    plot_spatial_agreement(pred_array, cdl_reclassed, mask_array, output_dir, year,
                           dataset_name='cdl', reference_label='CDL')

    print(f"\n--- Step 6: Export Results ---")
    export_validation_results(metrics, output_dir, year,
                              dataset_name='cdl', reference_label='USDA CDL')

    # Save reclassified reference raster
    reclass_path = os.path.join(output_dir, "validation", f"CDL_{year}_reclassified_13class.tif")
    with rasterio.open(clipped_path) as src:
        meta = src.meta.copy()
    meta.update({'dtype': 'uint8', 'nodata': 255})
    with rasterio.open(reclass_path, 'w', **meta) as dst:
        dst.write(cdl_reclassed[np.newaxis, :, :])
    print(f"  Saved reclassified CDL: {os.path.basename(reclass_path)}")

    print(f"\n  CDL VALIDATION COMPLETE")
    return metrics


def _run_dual_approach_validation(pred_array, ref_raw, mask_array, output_dir, year,
                                   merge_mapping, exclude_mapping, nodata_values,
                                   dataset_name, reference_label, clipped_path):
    """Run validation with both merge and exclude approaches for a given dataset."""
    all_metrics = {}

    approaches = {
        'merge': merge_mapping,
        'exclude': exclude_mapping,
    }
    approach_descriptions = {
        'merge': 'Ambiguous crops mapped to Other (class 12)',
        'exclude': 'Ambiguous crops excluded from metrics',
    }

    for approach, mapping in approaches.items():
        print(f"\n{'=' * 75}")
        print(f"  {reference_label} VALIDATION \u2014 {approach.upper()} approach")
        print(f"  ({approach_descriptions[approach]})")
        print(f"{'=' * 75}")

        ref_reclassed = reclassify_reference(ref_raw, mapping, nodata_values)

        # Show class distribution
        unique_ref, counts_ref = np.unique(ref_reclassed[ref_reclassed != 255], return_counts=True)
        print(f"\n  Reclassified class distribution ({approach}):")
        for uc, cc in sorted(zip(unique_ref, counts_ref), key=lambda x: -x[1]):
            print(f"    {CROP_CLASSES.get(uc, f'C{uc}'):<25} {cc:>10,} pixels")
        n_excluded = int(np.sum(ref_reclassed == 255))
        print(f"    {'(Excluded/unmapped)':<25} {n_excluded:>10,} pixels")

        # Compute metrics
        metrics = compute_validation_metrics(pred_array, ref_reclassed, mask_array)
        if metrics is None:
            print(f"  \u26a0 No valid pixels for {approach} approach.")
            continue

        print_validation_report(metrics, year,
                                dataset_label=f"{reference_label} ({approach})",
                                reference_name=reference_label)
        print_top_misclassifications(metrics, top_n=15,
                                     reference_label=f"{reference_label} ({approach})")

        plot_validation(metrics, pred_array, ref_reclassed, mask_array, output_dir, year,
                        dataset_name=dataset_name, approach=approach,
                        reference_label=reference_label)
        plot_spatial_agreement(pred_array, ref_reclassed, mask_array, output_dir, year,
                               dataset_name=dataset_name, approach=approach,
                               reference_label=reference_label)

        export_validation_results(metrics, output_dir, year,
                                  dataset_name=dataset_name, approach=approach,
                                  reference_label=reference_label)

        # Save reclassified raster
        reclass_path = os.path.join(output_dir, "validation",
                                     f"{dataset_name.upper()}_{year}_reclassified_{approach}.tif")
        with rasterio.open(clipped_path) as src:
            meta = src.meta.copy()
        meta.update({'dtype': 'uint8', 'nodata': 255})
        with rasterio.open(reclass_path, 'w', **meta) as dst:
            dst.write(ref_reclassed[np.newaxis, :, :])
        print(f"  Saved: {os.path.basename(reclass_path)}")

        all_metrics[approach] = metrics

    return all_metrics


def run_aafc_validation(results, bbox, output_dir):
    """Run AAFC validation (Canada) with both merge and exclude approaches."""
    print("\n" + "=" * 75)
    print("  VALIDATION: AAFC Annual Crop Inventory (Canada)")
    print("  Approaches: merge (ambiguous \u2192 Other) + exclude (ambiguous \u2192 skip)")
    print("=" * 75)

    sel_dates = results['selected_dates']
    year = _get_validation_year(sel_dates)
    print(f"\n  Pipeline year: {year}")
    print(f"  Selected dates: {sel_dates}")

    # Download
    # Cross-region performance note
    print(f"\n  \u2139 NOTE: The Prithvi model was trained on US crop data.")
    print(f"    Performance on Canadian agriculture may differ due to")
    print(f"    different crop distributions and growing conditions.")

    print(f"\n--- Step 1: Download AAFC {year} ---")
    aafc_path = download_aafc(bbox, year, output_dir)
    if aafc_path is None:
        return None

    # Clip/reproject
    print(f"\n--- Step 2: Clip & Reproject AAFC ---")
    clipped_path = clip_reference_to_prediction(aafc_path, output_dir, year, 'AAFC')
    if clipped_path is None:
        return None

    # Load arrays
    print(f"\n--- Step 3: Load Data ---")
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")

    with rasterio.open(pred_path) as src:
        pred_array = src.read(1)
    with rasterio.open(clipped_path) as src:
        ref_raw = src.read(1)
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            mask_array = src.read(1)

    print(f"  Prediction shape: {pred_array.shape}")
    print(f"  AAFC raw shape:   {ref_raw.shape}")

    # Show raw AAFC class distribution
    unique_raw, counts_raw = np.unique(ref_raw[ref_raw > 0], return_counts=True)
    print(f"\n  AAFC raw class distribution (top 10):")
    for uc, cc in sorted(zip(unique_raw, counts_raw), key=lambda x: -x[1])[:10]:
        print(f"    Code {uc:<5} {cc:>10,} pixels")

    # Run both approaches
    print(f"\n--- Step 4: Dual-Approach Validation ---")
    all_metrics = _run_dual_approach_validation(
        pred_array, ref_raw, mask_array, output_dir, year,
        merge_mapping=AAFC_TO_MODEL_CLASS_MERGE,
        exclude_mapping=AAFC_TO_MODEL_CLASS_EXCLUDE,
        nodata_values=AAFC_NODATA_VALUES,
        dataset_name='aafc',
        reference_label='AAFC',
        clipped_path=clipped_path,
    )

    print(f"\n" + "=" * 75)
    print(f"  AAFC VALIDATION COMPLETE")
    print(f"  Output directory: {os.path.join(output_dir, 'validation')}")
    print("=" * 75)

    return all_metrics


def run_eucropmap_validation(results, bbox, output_dir):
    """Run EUCROPMAP validation (Europe) with both merge and exclude approaches."""
    print("\n" + "=" * 75)
    print("  VALIDATION: JRC EUCROPMAP (Europe)")
    print("  Approaches: merge (ambiguous \u2192 Other) + exclude (ambiguous \u2192 skip)")
    print("=" * 75)

    sel_dates = results['selected_dates']
    year = _get_validation_year(sel_dates)
    print(f"\n  Pipeline year: {year}")
    print(f"  Selected dates: {sel_dates}")

    # Cross-region performance note
    print(f"\n  \u2139 NOTE: The Prithvi model was trained on US crop data.")
    print(f"    Performance on European agriculture may be significantly lower")
    print(f"    due to different crop types, field patterns, and phenology.")

    # Download (returns actual_year which may differ from requested year)
    print(f"\n--- Step 1: Download EUCROPMAP ---")
    result = download_eucropmap(bbox, year, output_dir)
    if result[0] is None:
        return None
    eucrop_path, actual_year = result

    if actual_year != year:
        print(f"\n  \u26a0 TEMPORAL MISMATCH: Prediction uses {year} imagery, "
              f"but EUCROPMAP reference is from {actual_year}.")
        print(f"    Land use changes between years may affect accuracy.")

    # Clip/reproject
    print(f"\n--- Step 2: Clip & Reproject EUCROPMAP ---")
    clipped_path = clip_reference_to_prediction(eucrop_path, output_dir, actual_year, 'EUCROPMAP')
    if clipped_path is None:
        return None

    # Load arrays
    print(f"\n--- Step 3: Load Data ---")
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")

    with rasterio.open(pred_path) as src:
        pred_array = src.read(1)
    with rasterio.open(clipped_path) as src:
        ref_raw = src.read(1)
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            mask_array = src.read(1)

    print(f"  Prediction shape:   {pred_array.shape}")
    print(f"  EUCROPMAP raw shape: {ref_raw.shape}")

    # Show raw EUCROPMAP class distribution
    unique_raw, counts_raw = np.unique(ref_raw[ref_raw > 0], return_counts=True)
    print(f"\n  EUCROPMAP raw class distribution (top 10):")
    for uc, cc in sorted(zip(unique_raw, counts_raw), key=lambda x: -x[1])[:10]:
        print(f"    Code {uc:<5} {cc:>10,} pixels")

    # Run both approaches
    print(f"\n--- Step 4: Dual-Approach Validation ---")
    all_metrics = _run_dual_approach_validation(
        pred_array, ref_raw, mask_array, output_dir, actual_year,
        merge_mapping=EUCROPMAP_TO_MODEL_CLASS_MERGE,
        exclude_mapping=EUCROPMAP_TO_MODEL_CLASS_EXCLUDE,
        nodata_values=EUCROPMAP_NODATA_VALUES,
        dataset_name='eucropmap',
        reference_label='EUCROPMAP',
        clipped_path=clipped_path,
    )

    print(f"\n" + "=" * 75)
    print(f"  EUCROPMAP VALIDATION COMPLETE")
    print(f"  Output directory: {os.path.join(output_dir, 'validation')}")
    print("=" * 75)

    return all_metrics


# ============================================================

def run_clms_croptype_validation(results, bbox, output_dir):
    """Run CLMS Crop Types validation (Europe) with both merge and exclude approaches.

    CLMS only classifies cropland areas. Non-crop areas ('No Cropland')
    are excluded from comparison. Validation evaluates crop-type accuracy
    within confirmed cropland areas only.

    Complements EUCROPMAP validation by providing:
    - 2023 data (no temporal mismatch with 2023 predictions)
    - More granular crop classes (19 types)
    - Crop-specific accuracy within confirmed cropland
    """
    print("\n" + "=" * 75)
    print("  VALIDATION: CLMS Crop Types (Europe)")
    print("  Approaches: merge (ambiguous crops \u2192 Other) + exclude (ambiguous \u2192 skip)")
    print("  Note: Only evaluates cropland areas (non-crop excluded)")
    print("=" * 75)

    sel_dates = results['selected_dates']
    year = _get_validation_year(sel_dates)
    print(f"\n  Pipeline year: {year}")
    print(f"  Selected dates: {sel_dates}")

    # Cross-region performance note
    print(f"\n  \u2139 NOTE: The Prithvi model was trained on US crop data.")
    print(f"    Performance on European crop types may differ significantly.")
    print(f"    CLMS Crop Types has 2023 data (potential year match!).")

    # Download (pixel-aligned to prediction)
    print(f"\n--- Step 1: Download CLMS Crop Types ---")
    result = download_clms_croptype(bbox, year, output_dir)
    if result[0] is None:
        print(f"\n  \u26a0 CLMS Crop Types validation skipped \u2014 data not available.")
        return None
    clms_path, actual_year = result

    if actual_year != year:
        print(f"\n  \u26a0 TEMPORAL MISMATCH: Prediction uses {year} imagery, "
              f"but CLMS reference is from {actual_year}.")
        print(f"    Land use changes between years may affect accuracy.")

    # Since download is pixel-aligned, skip reprojection
    print(f"\n--- Step 2: Load Data (pixel-aligned, no reprojection needed) ---")
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")

    with rasterio.open(pred_path) as src:
        pred_array = src.read(1)
    with rasterio.open(clms_path) as src:
        ref_raw = src.read(1)
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            mask_array = src.read(1)

    print(f"  Prediction shape:  {pred_array.shape}")
    print(f"  CLMS CT raw shape: {ref_raw.shape}")

    # Verify shapes match
    if pred_array.shape != ref_raw.shape:
        print(f"  \u26a0 Shape mismatch! Prediction: {pred_array.shape}, CLMS: {ref_raw.shape}")
        print(f"    Attempting reprojection via clip_reference_to_prediction...")
        clipped_path = clip_reference_to_prediction(clms_path, output_dir, actual_year, 'CLMS_CT')
        if clipped_path is None:
            return None
        with rasterio.open(clipped_path) as src:
            ref_raw = src.read(1)
        clms_path = clipped_path

    # Show raw CLMS class distribution
    valid_crop = (ref_raw > 0) & (ref_raw != 65535)
    unique_raw, counts_raw = np.unique(ref_raw[valid_crop], return_counts=True)
    print(f"\n  CLMS crop class distribution (top 10):")
    for uc, cc in sorted(zip(unique_raw, counts_raw), key=lambda x: -x[1])[:10]:
        name = CLMS_CT_NAMES.get(int(uc), f'Code {uc}')
        print(f"    {name:<30} (code {uc:<5}) {cc:>10,} pixels")
    n_nocrop = int(np.sum(ref_raw == 0))
    n_outside = int(np.sum(ref_raw == 65535))
    print(f"    {'No Cropland':<30} {'':5} {n_nocrop:>10,} pixels (excluded)")
    print(f"    {'Outside Area':<30} {'':5} {n_outside:>10,} pixels (excluded)")

    # Run both approaches
    print(f"\n--- Step 3: Dual-Approach Validation ---")
    all_metrics = _run_dual_approach_validation(
        pred_array, ref_raw, mask_array, output_dir, actual_year,
        merge_mapping=CLMS_CT_TO_MODEL_CLASS_MERGE,
        exclude_mapping=CLMS_CT_TO_MODEL_CLASS_EXCLUDE,
        nodata_values=CLMS_CT_NODATA_VALUES,
        dataset_name='clms_ct',
        reference_label='CLMS Crop Types',
        clipped_path=clms_path,
    )

    print(f"\n" + "=" * 75)
    print(f"  CLMS CROP TYPES VALIDATION COMPLETE")
    print(f"  Output directory: {os.path.join(output_dir, 'validation')}")
    print("=" * 75)

    return all_metrics


# ============================================================
# Unified Entry Point
# ============================================================

def run_validation(results, bbox, output_dir):
    """Auto-detect ALL overlapping regions and run every applicable validation.

    Uses bbox overlap (not centroid) to detect regions, so a bbox near the
    US-Canada border will run BOTH CDL and AAFC. A European bbox runs both
    EUCROPMAP and CLMS Crop Types.

    Returns dict keyed by dataset name, e.g.:
        {'cdl': metrics, 'aafc': {'merge': m1, 'exclude': m2}, ...}
    """
    regions = detect_regions(bbox)
    west, south, east, north = _extract_bbox_coords(bbox)

    print("\n" + "=" * 75)
    print("  MULTI-REGION CROP VALIDATION")
    print("=" * 75)
    print(f"  Bounding box: [{west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}]")

    REGION_INFO = {
        'us': ('USDA Cropland Data Layer (CDL)', 'CONUS, 30m, 2008-2024'),
        'canada': ('AAFC Annual Crop Inventory', 'Canada, 30m, 2009-2024'),
        'europe': ('JRC EUCROPMAP + CLMS Crop Types',
                   'EU, 10m; EUCROPMAP: 2018 & 2022, CLMS CT: 2017-2023'),
    }

    if not regions:
        print(f"\n  Detected overlapping regions: NONE")
        print(f"\n  ⚠ No validation dataset available for this bounding box.")
        print(f"    Supported regions:")
        print(f"      - US (CONUS):  lat 24-50°N, lon 125-66°W  →  USDA CDL")
        print(f"      - Canada:      lat 41-84°N, lon 141-52°W  →  AAFC")
        print(f"      - Europe:      lat 27-72°N, lon 32°W-45°E →  EUCROPMAP + CLMS CT")
        print(f"    Skipping validation.\n")
        return None

    print(f"  Detected overlapping regions: {', '.join(r.upper() for r in regions)}")
    for r in regions:
        if r in REGION_INFO:
            ds_name, ds_info = REGION_INFO[r]
            print(f"    • {r.upper()}: {ds_name} ({ds_info})")

    all_metrics = {}

    # --- US: USDA CDL ---
    if 'us' in regions:
        print(f"\n{'#' * 75}")
        print(f"  RUNNING US VALIDATION (CDL)")
        print(f"{'#' * 75}")
        cdl_metrics = run_cdl_validation(results, bbox, output_dir)
        if cdl_metrics is not None:
            all_metrics['cdl'] = cdl_metrics

    # --- Canada: AAFC ---
    if 'canada' in regions:
        print(f"\n{'#' * 75}")
        print(f"  RUNNING CANADA VALIDATION (AAFC)")
        print(f"{'#' * 75}")
        aafc_metrics = run_aafc_validation(results, bbox, output_dir)
        if aafc_metrics is not None:
            all_metrics['aafc'] = aafc_metrics

    # --- Europe: EUCROPMAP + CLMS Crop Types ---
    if 'europe' in regions:
        print(f"\n{'#' * 75}")
        print(f"  RUNNING EUROPEAN VALIDATION (EUCROPMAP + CLMS CT)")
        print(f"{'#' * 75}")

        eucropmap_metrics = run_eucropmap_validation(results, bbox, output_dir)
        if eucropmap_metrics:
            all_metrics['eucropmap'] = eucropmap_metrics

        clms_metrics = run_clms_croptype_validation(results, bbox, output_dir)
        if clms_metrics:
            all_metrics['clms_ct'] = clms_metrics

    # --- Final Summary ---
    print(f"\n" + "=" * 75)
    print(f"  ALL VALIDATIONS COMPLETE")
    print(f"  Regions checked: {', '.join(r.upper() for r in regions)}")
    if all_metrics:
        print(f"  Datasets with results: {', '.join(all_metrics.keys())}")
    else:
        print(f"  ⚠ No datasets returned valid results.")
    print("=" * 75)

    return all_metrics if all_metrics else None
