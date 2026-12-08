# MMS Turbulence Lab: Project Summary

## Purpose

MMS Turbulence Lab is a web application for studying plasma turbulence with data from NASA's Magnetospheric Multiscale (MMS) mission. It reads level 2 data (FSM: level 3) directly from the MMS Science Data Center (SDC) at LASP and turns an interval of interest into the standard set of turbulence diagnostics: event overview, upstream solar wind and region, plasma parameters, power and wavelet spectra, probability density functions, structure functions, scale-dependent kurtosis, the energy cascade rate and the partial variance of increments (PVI). Everything runs in the browser, with no local installation or data download needed.

- Live app: https://mms-turbulence-lab.streamlit.app
- Source: https://github.com/dwojcik1/mms-data-slicer
- Author: Dariusz A. Wójcik, https://dwojcik1.github.io

## Workflow

The app is organised as a sequence of pages in the sidebar, grouped by step.

| Group | Page | What it does |
| --- | --- | --- |
| Data | Load Data | Choose instrument, data rate, product, spacecraft (one or all four) and time window; see the data availability of the day, the burst segments and a download estimate; build a list of several products for one interval. Also plots orbits and reads uploaded CDF files. |
| Inspect | Event Overview | The standard MMS event plot: B, E, density, ion and electron velocity, temperature and ion and electron energy spectrograms on a shared time axis. Each panel loads on its own and is kept for the interval. |
| | Time Series | Every loaded dataset, stacked on one time axis; four-spacecraft data overlaid in the MMS colours. |
| | Interval Summary | Coverage and gaps, mean field, fluctuation amplitude, variance anisotropy, correlation time, stationarity, statistics of every variable. |
| | Solar Wind and Region | Upstream solar wind from OMNI, the position against model magnetopause and bow shock, the region label, and the measured field against IGRF plus Tsyganenko T96. |
| Plasma | Plasma Parameters | β, Alfvén speed and Mach number, characteristic frequencies, inertial lengths, gyroradii, their Taylor-shifted frequencies and the spacecraft separation in plasma scales. |
| Spectra | Power Spectral Density (PSD) | Welch spectrum of a variable or of the trace of a vector, split into power-law ranges and classified against the plasma scales; variance anisotropy, compressibility and θ_BV below it. |
| | Wavelet Spectrogram | Morlet wavelet power in PSD units with the cone of influence and the plasma frequencies. |
| Statistics | PDF and Moments | PDFs of values or increments, kernel density estimates, moments with uncertainties, turbulence intensity. |
| | Structure Functions | S_p(τ) up to order 6, scale-dependent kurtosis, scaling exponents ζ_p, extended self-similarity. |
| | Energy Cascade Rate | Politano–Pouquet third-order law from FPI ion moments and FGM, ε against lag with the inertial range marked. |
| | Partial Variance of Increments (PVI) | PVI at any lag, with the strongest events listed. |

The sidebar is the command centre: it shows the loaded data, steps to the window before or after, reopens recent requests, sets the plot resolution and holds the export tools and the share link. The address carries the request (?sc, t0, t1, p), so a link or a reload reopens the same interval and page. Every analysis figure has an Export Figure menu: PDF or SVG at 88 or 180 mm, fixed font, and a methods paragraph.

## Data

- **Source.** SDC file API (LASP), with NASA CDAWeb as a second source for survey data. The newest public data date is read from the SDC, so the selectable range is always current.
- **Instruments.** FGM, SCM, FSM, EDP, EDI, FPI, HPCA, FEEPS, EIS and MEC. Data rates, datatypes and variables follow the PySPEDAS MMS load routines, restricted to what the SDC publishes (`catalog.py`).
- **Availability.** For the chosen day the app draws the files of every data rate, the burst intervals with the scientist-in-the-loop comments and the survey modes, and lets the user pick a burst interval directly.
- **Download estimate.** Before loading, the app lists the files needed, their size and how much is already cached, and gives the expected time as a range. The model uses the measured download rate (updated after every download), a per-file overhead and the CDF parsing time; it was calibrated against downloads of 4 to 256 MB.
- **Caching.** Downloaded CDF files are kept in a local file cache, and parsed datasets in a disk cache (`.cache/mms_data`, 30 days, 5 GB by default). Results of expensive computations are cached in memory per session.
- **Coordinates.** GSE and GSM as published, and LMN from minimum variance analysis of the loaded interval.

## Methods

### Spectra

- **PSD:** Welch (1967) method with a Hann window and half-overlapping segments. The trace of a vector is the sum of the component spectra.
- **Spectral ranges:** the spectrum is averaged in 20 log-spaced bins per decade, so every decade weighs the same. It is then split into non-overlapping power-law ranges by dynamic programming; the number of ranges is chosen by the Bayesian information criterion. Ranges can also be set by hand or found from a target index.
- **Range names** come from where a range sits against the characteristic frequencies, not from its slope:

  | Range | Frequencies | Typical magnetic index | References |
  | --- | --- | --- | --- |
  | Energy-containing | below 1/(2π τ_c), with τ_c the correlation time | about −1 | Matthaeus and Goldstein 1986 |
  | Inertial | up to the ion break | −5/3 to −3/2 | |
  | Sub-ion (kinetic) | ion break to electron break | about −2.8 | Alexandrova et al. 2009; Sahraoui et al. 2010 |
  | Sub-electron | above the electron break | −3.5 to −4, or exponential | Alexandrova et al. 2012; Sahraoui et al. 2013 |

  - The ion break is placed at the Taylor-shifted frequency of the larger of ρ_i and d_i (Chen et al. 2014); the electron break at that of ρ_e, where it is observed (Alexandrova et al. 2012; Sahraoui et al. 2013).
  - A range with no clear majority on either side of a break is a transition range (Kiyani et al. 2015).
  - A range starting above 0.4 of the Nyquist frequency is instrument roll-off.
  - Without plasma parameters the ranges are only numbered.
- **Wavelets:** Morlet wavelet (ω0 = 6) after Torrence and Compo (1998), scaled to PSD units as 2Δt|W|², computed on a uniform grid with data gaps blanked.

### Statistics

- **Moments:** mean, spread, skewness and flatness with uncertainties from the number of independent samples N = T/τ_c, where τ_c is the time for the autocorrelation to fall to 1/e.
- **Turbulence intensity:** Ti = 100 σ/|⟨x⟩| in percent (Fuchs et al. 2022, Phys. Fluids 34, 101801). For a vector field σ is the total fluctuation √(Σσ_i²) and ⟨x⟩ the mean field.
- **Kernel density estimates:** six kernels, evaluated by binned FFT convolution, with the Silverman bandwidth times a user factor.
- **Structure functions:**
  - S_p(τ) = ⟨|δx(τ)|^p⟩ for p = 1 to 6.
  - Scale-dependent kurtosis K(τ) = ⟨δx⁴⟩/⟨δx²⟩².
  - Scaling exponents with extended self-similarity (Benzi et al. 1993), compared with the K41 and She–Lévêque predictions.
- **Energy cascade rate:** ε± = 3⟨(δz∓·Û)|δz±|²⟩/(4Uτ) with Elsasser fields z± = v ± b, b = B/√(μ₀ρ) at the mean density, Taylor's hypothesis along the mean flow U (Politano and Pouquet 1998; Sorriso-Valvo et al. 2007). FPI DIS moments (burst for intervals up to 3 h, else fast) with FGM averaged over each FPI sample. The inertial range runs from the Taylor-shifted larger of ρ_i and d_i to the correlation time of B; standard errors count one independent sample per lag.
- **Anisotropy:** σ²⊥/σ²∥ about the interval mean field, compressibility σ²(|B|)/Σσ²(B_i), θ_BV between the mean field and the mean ion flow, and on request P⊥/P∥ against frequency.
- **PVI:** |ΔB(t, τ)| / √⟨|ΔB|²⟩ (Greco et al. 2008, 2018), averaged over the whole interval or over a moving window. Each value is placed at the centre of its increment.
- **Gaps:** all increments are computed on a uniform time grid with gaps as NaN, so an increment never spans a data gap.

### Solar wind and region

- **Upstream conditions:** 1-min OMNI (King and Papitashvili 2005), already time-shifted to the bow shock nose. It is read from the CDAWeb REST service and kept in a day cache. The page shows field, speed, density, dynamic pressure, β, Alfvén and magnetosonic Mach numbers, cone angle and SYM-H.
- **Magnetopause:** Shue et al. (1998), driven by the OMNI dynamic pressure and B_z (GSM), evaluated in GSM.
- **Bow shock:** the Fairfield (1971) average surface, with the coefficients of the SPEDAS `bshock_2` routine (nose at 14.33 R_E). It is scaled self-similarly so the nose matches the OMNI bow shock nose, which OMNI computes from the Farris and Russell (1994) standoff distance.
- **Region:** each MEC position (30 s) is classed as magnetosphere, magnetosheath or solar wind.
  - Inside or outside each surface is decided in the position's own direction from the Earth, with both surfaces taken as rotationally symmetric about the X axis.
  - Distances are the shortest ones to each surface.
  - Within 1 R_E of the magnetopause or 1.5 R_E of the bow shock, the label adds "near the boundary", about the scatter of the models.
- **Boundary plot:** both model surfaces in the X GSE, ±√(Y² + Z²) plane, with the spacecraft orbit 16 h either side of the interval and the Earth to scale, day side towards the Sun.
- **|B| / |B_IMF|:** when FGM is loaded, this ratio is shown as an independent check. It is about 1 in the solar wind and 2 to 4 in the magnetosheath.
- **Model field:** IGRF plus T96 (Tsyganenko 1995; Tsyganenko and Stern 1996), computed with the `geopack` package at the MEC positions. The IGRF-14 coefficients ship in `assets/igrf`, so the model needs no download and runs on a read-only install.
  - Driven by OMNI P_dyn, B_y, B_z and SYM-H in place of Dst.
  - Compared with 30-s means of FGM in GSE or GSM.
  - The app warns outside the T96 fitting range, and when the spacecraft is not inside the magnetopause.

### Plasma parameters

- **Inputs:** FGM field and FPI ion and electron moments, as medians over the interval.
- **Outputs:**
  - plasma β
  - Alfvén speed and Alfvén Mach number
  - ion and electron gyrofrequencies, lower hybrid frequency and plasma frequencies
  - inertial lengths and gyroradii
  - the Taylor-shifted frequency f = V/(2π ℓ) of every length
- **Taylor's hypothesis:** the app warns when V/V_A < 2, where Taylor's hypothesis is unreliable.
- **Separation:** spacecraft separations come from MEC positions, with the quality factor, elongation and planarity of the tetrahedron.

## Code

| File | Role |
| --- | --- |
| `main.py` | Streamlit app: navigation, data form, sidebar, analysis pages, export |
| `catalog.py` | Instruments, data rates, datatypes, variables and units |
| `downloader.py` | SDC and CDAWeb access, OMNI solar wind, CDF reading, file and dataset caches, availability, download estimate |
| `physics.py` | Spectra, range fitting and classification, wavelets, statistics, structure functions, cascade rate, anisotropy, PVI, plasma parameters, formation geometry, boundary models, region, Tsyganenko field |
| `export.py` | Journal-width PDF and SVG figures with fixed fonts, redrawn with Matplotlib on request |
| `plots.py` | Plotly figures, spectrograms, automatic legend placement, orbit plots |
| `styles.py` | Theme |
| `mission_svg.py` | Diagrams in the Mission Info dialog |

### Stack

- Python 3.11 or newer (NumPy 2.3 and SciPy 1.17 need it); 3.13 is used on Streamlit Cloud.
- Streamlit 1.68.
- NumPy, SciPy and pandas for computation.
- Plotly for figures.
- cdflib for reading CDF files.
- requests for HTTP access.
- geopack for IGRF and the Tsyganenko models.

### Performance

- **Downloads:** run in parallel threads over a pooled HTTP session with retries.
- **Imports:** heavy libraries are imported only where they are used.
- **Plotting:** time series are reduced for display with a min/max envelope, so spikes survive, while all analysis uses the full data. The Plot Resolution setting in the sidebar controls how many points are drawn.

## Deployment

The app runs on Streamlit Community Cloud from the `main` branch. A push to `main` redeploys it. Dependencies are pinned in `requirements.txt`, and the theme and toolbar settings are in `.streamlit/config.toml`.

## References

- Alexandrova, O., et al. (2009). Universality of solar-wind turbulent spectrum from MHD to electron scales. Phys. Rev. Lett. 103, 165003.
- Alexandrova, O., et al. (2012). Solar wind turbulent spectrum at plasma kinetic scales. ApJ 760, 121.
- Benzi, R., et al. (1993). Extended self-similarity in turbulent flows. Phys. Rev. E 48, R29.
- Burch, J. L., et al. (2016). Magnetospheric Multiscale overview and science objectives. Space Sci. Rev. 199, 5.
- Chen, C. H. K., et al. (2014). Ion-scale spectral break of solar wind turbulence at high and low beta. Geophys. Res. Lett. 41, 8081.
- Fairfield, D. H. (1971). Average and unusual locations of the Earth's magnetopause and bow shock. J. Geophys. Res. 76, 6700.
- Farris, M. H., and Russell, C. T. (1994). Determining the standoff distance of the bow shock: Mach number dependence and use of models. J. Geophys. Res. 99, 17681.
- Fuchs, A., et al. (2022). An open source package to perform basic and advanced statistical analysis of turbulence data and other complex systems. Phys. Fluids 34, 101801.
- Greco, A., et al. (2008). Intermittent MHD structures and classical discontinuities. Geophys. Res. Lett. 35, L19111.
- Greco, A., et al. (2018). Partial variance of increments method in solar wind observations and plasma simulations. Space Sci. Rev. 214, 1.
- King, J. H., and Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. J. Geophys. Res. 110, A02104.
- Kiyani, K. H., et al. (2015). Dissipation and heating in solar wind turbulence: from the macro to the micro and back again. Phil. Trans. R. Soc. A 373, 20140155.
- Matthaeus, W. H., and Goldstein, M. L. (1986). Low-frequency 1/f noise in the interplanetary magnetic field. Phys. Rev. Lett. 57, 495.
- Sahraoui, F., et al. (2009). Evidence of a cascade and dissipation of solar-wind turbulence at the electron gyroscale. Phys. Rev. Lett. 102, 231102.
- Sahraoui, F., et al. (2010). Three dimensional anisotropic k spectra of turbulence at subproton scales in the solar wind. Phys. Rev. Lett. 105, 131101.
- Sahraoui, F., et al. (2013). Scaling of the electron dissipation range of solar wind turbulence. ApJ 777, 15.
- Shue, J.-H., et al. (1998). Magnetopause location under extreme solar wind conditions. J. Geophys. Res. 103, 17691.
- Torrence, C., and Compo, G. P. (1998). A practical guide to wavelet analysis. Bull. Amer. Meteor. Soc. 79, 61.
- Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause. J. Geophys. Res. 100, 5599.
- Tsyganenko, N. A., and Stern, D. P. (1996). Modeling the global magnetic field of the large-scale Birkeland current systems. J. Geophys. Res. 101, 27187.
- Welch, P. (1967). The use of fast Fourier transform for the estimation of power spectra. IEEE Trans. Audio Electroacoust. 15, 70.
