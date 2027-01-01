# WildfireIQ: Dataset Documentation & Provenance

## 1. Dataset Overview & Provenance
The **WildfireIQ** platform utilizes empirical historical weather, vegetation, and wildfire records extracted from the **Portugal Wildfire Research** repository, which is derived from the European Space Agency & Orion AI Lab **Mesogeos** datacube.

- **Primary Repository**: [Portugal Wildfire Research](https://github.com/Aser-Abdelfatah/Portugal-Wildfire-Research)
- **Upstream Datacube**: [Mesogeos Wildfire Danger Datacube](https://github.com/Orion-AI-Lab/mesogeos)
- **Geographic Domain**: Mainland Portugal (Western Iberian Peninsula)
- **Coordinate Bounding Box**:
  - Latitude: $36.95°\text{N}$ to $42.15°\text{N}$
  - Longitude: $-9.48°\text{W}$ to $-6.22°\text{W}$
- **Coordinate Reference System**: EPSG:4326 (WGS84 Ellipsoid)
- **Observation Period**: April 1, 2006 to September 28, 2022 (16.5 years)

---

## 2. Dataset Dimensions & Volume
- **Raw Burned Records**: 34,569 rows, 51 columns (17.21 MB CSV)
- **Raw Unburned Baseline Records**: 36,794 rows, 52 columns (17.37 MB CSV)
- **Unified Cleaned Dataset**: 71,363 rows, 15 columns (8.8 MB CSV / 4.1 MB Parquet)
- **Class Proportions**:
  - `Burned / Wildfire (1)`: 34,569 records (48.44%)
  - `Unburned / Baseline (0)`: 36,794 records (51.56%)

---

## 3. Data Dictionary & Measurement Units

| Standardized Attribute | Original Field | Measurement Unit | Data Type | Physical Interpretation |
|---|---|---|---|---|
| `temperature` | `t2m` | Degrees Celsius (°C) | Float64 | 2m atmospheric air temperature converted from Kelvin ($T_{°C} = T_K - 273.15$) |
| `relative_humidity` | `rh` | Percentage (%) | Float64 | Atmospheric moisture saturation fraction scaled to percentage ($RH = rh \times 100$) |
| `wind_speed` | `wind_speed` | Kilometers per hour (km/h) | Float64 | Horizontal wind velocity converted from m/s ($v_{km/h} = v_{m/s} \times 3.6$) |
| `rainfall` | `tp` | Millimeters (mm) | Float64 | Total precipitation accumulation converted from meters ($P = tp \times 1000$), clipped $\ge 0$ |
| `ndvi` | `ndvi` | Index [-1.0, 1.0] | Float64 | Normalized Difference Vegetation Index from satellite multispectral surface reflectance |
| `soil_moisture` | `smi` | Index [0.0, 1.0] | Float64 | Soil Moisture Index representing root-zone volumetric water availability |
| `forest_cover` | `lc_forest` | Percentage (%) | Float64 | Forest canopy land-cover proportion per spatial grid cell ($FC = lc\_forest \times 100$) |
| `elevation` | `dem` | Meters (m) | Float64 | Digital Elevation Model altitude above mean sea level |
| `latitude` | `y` | Decimal Degrees (°N) | Float64 | WGS84 Northing coordinate |
| `longitude` | `x` | Decimal Degrees (°W) | Float64 | WGS84 Westing coordinate |
| `date` | `time` | ISO-8601 Date | Datetime64 | Observation timestamp (`YYYY-MM-DD`) |
| `fire_class` | Target | Binary [0, 1] | Int64 | Ground-truth label: `1` = Wildfire Event, `0` = Unburned Baseline |

---

## 4. Leakage Prevention Protocol
The following attributes were explicitly identified as target leakage or post-fire response variables and purged prior to model training:
1. `burned_areas`: Final burn perimeter surface area measured after extinguishment.
2. `ignition_points`: Post-fire point-of-origin labels.
3. `lst_day` & `lst_night`: Land Surface Temperature contemporaneous radiance signatures reflecting active flame radiation.
4. `lai`: Leaf Area Index measured after canopy consumption.

---

## 5. Chronological Partitioning
To guarantee true operational forward generalization without temporal leakage:
- **Training Subset (70%)**: 2006-04-01 to 2017-10-05 | 49,954 records | 48.67% Fire
- **Validation Subset (15%)**: 2017-10-05 to 2020-03-09 | 10,704 records | 48.63% Fire
- **Test Holdout (15%)**: 2020-03-10 to 2022-09-28 | 10,705 records | 47.17% Fire
