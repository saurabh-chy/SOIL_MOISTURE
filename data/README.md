# Data

Raw data are not stored in this repository. Download them from the providers and place them as below.

```
data/raw/caf/       unpacked CAF_Sensor_Dataset_2.zip (contains caf_sensors/, QC/, CAF_sensors.shp ...)
data/raw/oznet/     ISMN download for OZNET (zip, Header+values format)
```

## Cook Agronomy Farm (required)

- Source: USDA Ag Data Commons, doi:10.15482/USDA.ADC/1349683
- Direct file (as listed on catalog.data.gov): https://ndownloader.figshare.com/files/44335805
- Unzip so that `data/raw/caf/caf_sensors/Daily/CAF003.txt` exists.
- Failures are defined as missing daily readings after a sensor's first valid value. The
  `flatsVW_*` flags are not used: at 60-150 cm soil water barely changes within 24 h, so the
  flat-line rule fires on most readings.

## OZNET (second network)

1. Log in at https://ismn.earth/en/ and open Data Access.
2. Tick only Oceania > OZNET; time range 2001/09/01 to 2021/09/01.
3. More Options: soil moisture, soil temperature, air temperature, precipitation; all depths.
4. Download: "Variables stored in separate files (Header+values)"; gap filling OFF; quality
   flags NOT restricted to "Good".
5. Unzip into `data/raw/oznet/`.

Record the download date and settings here when you download:

- OZNET requested 23 Dec 2026 (file Data_separate_files_header_20010901_20210901_14345_QIbr_20261223.zip),
  settings as above. Soil moisture and soil temperature were returned; no precipitation or air temperature.
- Unzip into `data/raw/oznet/` so that `data/raw/oznet/OZNET/<station>/*.stm` exists.

## Further ISMN networks (multi-network study)

1. At https://ismn.earth/en/ Data Access, tick SCAN, SNOTEL, USCRN, SOILSCAPE, TxSON, iRON, PBO_H2O, REMEDHUS,
   SMOSMANIA, HOBE, FMI, RSMN, TERENO, CTP_SMTMN, MAQU, SASMAS (and AMMA-CATCH, which the analysis excludes);
   time range 2000/01/01 to the present; variable soil moisture, all depths.
2. Download "Variables stored in separate files (Header+values)", gap filling OFF, quality flags not restricted.
   The full download is about 1.7 GB; SCAN and SNOTEL can be downloaded separately.
3. Unzip so that `data/raw/ismn/<NETWORK>/<station>/*.stm` exists (for example `data/raw/ismn/SCAN/...`).

Requested 25 Dec 2026 (file Data_separate_files_header_20000101_20261225_14345_HfUX_20261225.zip).
