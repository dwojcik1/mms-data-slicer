# MMS Turbulence Lab

Load field and particle data from NASA's Magnetospheric Multiscale (MMS) mission on one or all four spacecraft and study them in the browser: event overviews, the upstream solar wind and the region of the interval, plasma parameters, power and wavelet spectra with spectral ranges classified by plasma scale, PDFs, turbulence intensity, structure functions, scale-dependent kurtosis, the energy cascade rate and PVI.

Live app: https://mms-turbulence-lab.streamlit.app

## What it does

**Data**

- **Loads MMS level 2 data** (FSM: level 3) straight from the MMS Science Data Center at LASP, with NASA CDAWeb as a second source for survey data. The newest public data date is read from the SDC, so the date range is always current.
- **Instruments:** FGM, SCM, FSM, EDP, EDI, FPI, HPCA, FEEPS, EIS and MEC, on one or all four spacecraft. Data rates, datatypes and variables follow the PySPEDAS MMS load routines, restricted to what the SDC publishes (see `catalog.py`).
- **Several products at once:** build a load list (for example FGM, FPI ions and FEEPS) for one interval.
- **Data availability:** a day timeline of the chosen instrument's files at every data rate, the burst intervals with the scientist-in-the-loop comments, and the survey modes. Pick a burst interval to load it.
- **Download estimate:** the size of the files a request needs, how much is already cached and the expected time as a range, from the measured download rate, with a warning before long first loads (FEEPS survey files are 90 to 250 MB per day).
- **Stepping and history:** load the window just before or after the current one, or go back to a recent request, from the sidebar.

**Inspect**

- **Event overview:** B, E, density, ion and electron velocity, temperature and ion and electron energy spectrograms on a shared time axis, the standard MMS event plot.
- **Time series** drawn with a min/max envelope so short spikes survive display subsampling; lines break at data gaps. Several datasets are stacked on one time axis, and four-spacecraft data are overlaid per component in the usual MMS colours.
- **Formation:** separations, quality factor, elongation and planarity of the tetrahedron from MEC positions.
- **Solar wind and region:** upstream solar wind and SYM-H from 1-min OMNI, the spacecraft position against the Shue et al. (1998) magnetopause and the Fairfield (1971) bow shock scaled to the OMNI shock nose, and a label for the interval (solar wind, magnetosheath or magnetosphere, and whether it is near a boundary). The measured field is compared with IGRF plus the Tsyganenko T96 model.
- **Interval summary:** coverage and gaps of every dataset; mean field, fluctuation amplitude δ/|⟨V⟩|, variance anisotropy, correlation time, number of correlation times and stationarity for vector fields; statistics of every variable.

**Plasma**

- **Plasma parameters** from FGM and FPI: β, Alfvén speed and Mach number, gyro, lower hybrid and plasma frequencies, inertial lengths and gyroradii, their Taylor-shifted frequencies, and the spacecraft separation in plasma scales.

**Spectra**

- **Power spectral density** (Welch) of any variable or of the trace of a vector, split into non-overlapping power-law ranges found automatically (piecewise fit, number of ranges by the Bayesian information criterion), set by hand, or found from a target index. Ranges are named (energy-containing, inertial, ion transition, sub-ion, sub-electron) from where they sit against the correlation frequency and the Taylor-shifted ion and electron scales, which can be marked on the spectrum; the slope only confirms the name. Below the spectrum: variance anisotropy, magnetic compressibility and θ_BV, the angle between the mean field and the flow that sets which spectrum (k⊥ or k∥) the spacecraft samples, with an optional anisotropy spectrum P⊥/P∥.
- **Wavelet spectrogram** (Morlet) of B, E or V, scaled to PSD units, with the cone of influence and the ion gyro, lower hybrid and electron gyro frequencies.

**Statistics**

- **PDFs** of values or increments with histograms, kernel density estimates (six kernels, adjustable bandwidth) and a Gaussian reference; moments with uncertainties from the number of independent samples, percentiles, robust spread, correlation time and the turbulence intensity of Fuchs et al. (2022).
- **Structure functions** S_p(τ) up to order 6, **scale-dependent kurtosis** and scaling exponents ζ_p, with extended self-similarity and the K41 and She–Lévêque predictions.
- **Energy cascade rate** from the Politano–Pouquet third-order law, using the FPI ion moments and FGM field: ε, ε⁺ and ε⁻ against lag with the inertial range marked, averaged over a chosen range.
- **Partial variance of increments (PVI)** at any lag, averaged over the interval or a moving window, with the strongest events listed.

**Export** data to CSV or text, or the original CDF files. **Figures** export as PDF or SVG at single (88 mm) or double (180 mm) column width with a fixed font size, each with a methods paragraph listing the parameters used. **Shareable links:** the address holds the spacecraft, products, interval and page, so a copied link or a reload reopens the same view. **Orbit plots** of the four spacecraft in GSE, GSM, SM or GEO.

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
- Increments, PVI and wavelets are computed on a uniform time grid, so an increment never spans a data gap.
- Taylor-shifted frequencies assume the flow is much faster than the Alfvén speed; the app warns when V/V_A < 2.
- FEEPS and EIS omnidirectional spectra are the median over the working telescopes, which is robust to a single bad eye. The FEEPS integral channel is removed. Flat-field corrections are not applied, so use PySPEDAS for publication-grade energetic particle spectra.
- FEEPS survey files are large (90 to 250 MB per day); the first load of a day takes a while, later loads use the local file cache.
- LMN coordinates for FGM come from minimum variance analysis of the loaded interval.
- The region label comes from empirical boundary models, which scatter by about 1 R_E (magnetopause) and 1.5 R_E (bow shock); near a boundary, confirm it in the data. T96 describes the field inside the magnetopause only, and SYM-H stands in for Dst.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Streamlit app: data form, analysis pages, export |
| `catalog.py` | Instruments, data rates, datatypes, variables and units |
| `downloader.py` | SDC and CDAWeb download, OMNI solar wind, CDF reading, disk cache, data availability |
| `physics.py` | PSD, spectral ranges, wavelets, statistics, structure functions, cascade rate, anisotropy, PVI, plasma parameters, formation, magnetopause and bow shock models, region, Tsyganenko field |
| `export.py` | Journal-width PDF and SVG figures, redrawn with Matplotlib |
| `plots.py` | Plotly figures, spectrograms, orbit plots |
| `styles.py` | Theme |
| `mission_svg.py` | Diagrams in the mission dialog |

## Author

Dariusz A. Wójcik, https://dwojcik1.github.io

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC). This work was supported by the THEMIS mission under WBS 960804.01.01.01.

This work relies on the efforts of the whole MMS team, including instrument development, science operations and the Science Data Center at the University of Colorado. Mission overview: Burch et al. (2016), Space Sci. Rev., doi:10.1007/s11214-015-0164-9.
