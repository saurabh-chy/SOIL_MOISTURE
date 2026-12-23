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

## OZNET (second network, in progress)

1. Log in at https://ismn.earth/en/ and open Data Access.
2. Tick only Oceania > OZNET; time range 2001/09/01 to 2021/09/01.
3. More Options: soil moisture, soil temperature, air temperature, precipitation; all depths.
4. Download: "Variables stored in separate files (Header+values)"; gap filling OFF; quality
   flags NOT restricted to "Good".
5. Save the zip in `data/raw/oznet/` (no need to unzip). Read it with `pip install ismn`.

Record the download date and settings here when you download:

- OZNET downloaded: [date], settings as above.
