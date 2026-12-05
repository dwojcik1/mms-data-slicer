# MMS Turbulence Lab

Load and analyse NASA Magnetospheric Multiscale (MMS) data in the browser: fields and particles, spectra, PDFs, PVI and energy spectrograms.

Live app: https://mms-data-slicer.streamlit.app

## What it does

- **Loads MMS level 2 data** (FSM: level 3) straight from the MMS Science Data Center at LASP, with NASA CDAWeb as a second source for survey data. The newest public data date is read from the SDC, so the date range is always current.
- **Instruments:** FGM, SCM, FSM, EDP, EDI, FPI, HPCA, FEEPS, EIS and MEC, on all four spacecraft. Data rates, datatypes and variables follow the PySPEDAS MMS load routines, restricted to what the SDC publishes (see `catalog.py`).
- **Time series** of field vectors, densities, temperatures and spacecraft potential, drawn with a min/max envelope so short spikes survive display subsampling.
- **Energy spectrograms** for FEEPS, EIS, FPI and HPCA: omnidirectional spectra on a log energy axis.
- **Power spectral density** (Welch) with one or two power-law fits for the inertial and kinetic ranges.
- **PDFs and moments:** histograms and kernel density estimates, skewness, kurtosis and flatness.
- **Partial variance of increments (PVI)** at any lag, with a threshold for intermittent structures.
- **Orbit plots** of the four spacecraft in GSE, GSM, SM or GEO.
- **Export** to CSV or text, or the original CDF files.

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

Python 3.14 needs numpy 2.3 or newer (pinned in `requirements.txt`).

## Notes on the data

- Burst data exist only for selected intervals. The form lists the burst segments that cover the chosen window before you load.
- FEEPS and EIS omnidirectional spectra are the median over the working telescopes, which is robust to a single bad eye. The FEEPS integral channel is removed. Flat-field corrections are not applied, so use PySPEDAS for publication-grade energetic particle spectra.
- FEEPS survey files are large (90 to 250 MB per day); the first load of a day takes a while, later loads use the local file cache.
- LMN coordinates for FGM come from minimum variance analysis of the loaded interval.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Streamlit app: data form, analysis pages, export |
| `catalog.py` | Instruments, data rates, datatypes, variables and units |
| `downloader.py` | SDC and CDAWeb download, CDF reading, disk cache, data availability |
| `physics.py` | PSD, statistics, PVI |
| `plots.py` | Plotly figures, spectrograms, orbit plots |
| `styles.py` | Theme |
| `mission_svg.py` | Diagrams in the mission dialog |

## Acknowledgements

This work relies on the efforts of the whole MMS team, including instrument development, science operations and the Science Data Center at the University of Colorado. Mission overview: Burch et al. (2016), Space Sci. Rev., doi:10.1007/s11214-015-0164-9.
