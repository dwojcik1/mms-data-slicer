# MMS Turbulence Laboratory - Project Summary

## 1. Executive Overview
The **MMS Turbulence Laboratory** is a specialized Python-based application designed for the high-resolution analysis of space plasma turbulence using data from NASA's **Magnetospheric Multiscale (MMS)** mission. It serves as a bridge between raw telemetry and publication-quality physical insight, focusing on magnetic field fluctuations, spectral properties, and intermittent structures in the Earth's magnetosphere.

The application is built on **Streamlit** for the frontend, with a backend built on **SciPy**, **NumPy** and **cdflib**. Instrument products follow the PySPEDAS MMS load routines (see `catalog.py`) but are read directly from the CDF files.

---

## 2. Technological Infrastructure

### 2.1 Core Stack
*   **Frontend**: Streamlit (Reactive web framework).
*   **Visualization**: Plotly (Interactive GPU-accelerated charts).
*   **Computation**: NumPy (Vectorized operations), SciPy (Signal processing/Statistics), Pandas (Time-series management).
*   **Data Retrieval**: MMS Science Data Center file API (LASP), `cdasws` (NASA CDAWeb API) and `cdflib` (CDF file parsing).

### 2.2 Performance Optimizations
The application implements a multi-layered optimization strategy to handle high-cadence MMS data (up to 128Hz or more):

*   **Parallel Data Ingestion**:
    *   `downloader.py` utilizes `concurrent.futures.ThreadPoolExecutor` to download multiple CDF files simultaneously.
    *   Implements a thread-safe `requests.Session` with connection pooling and automatic retries (Backoff Factor 0.5) to handle network instability.
*   **Intelligent Caching**:
    *   **Disk Cache**: Raw CDF data is cached locally on disk (`.cache/mms_data`) to survive restarts.
    *   **Memory Cache**: `st.cache_data` is strictly applied to expensive transforms (LMN rotation) and physics computations (PSD, PDF) with a 1-hour TTL.
    *   **Resource Cache**: Heavy clients (CDAWeb) are cached via `st.cache_resource`.
*   **Lazy Loading**:
    *   Heavy scientific libraries (`scipy.signal`, `scipy.stats`, `matplotlib`) are imported only inside the functions that use them, significantly reducing initial startup time.
*   **Telemetry**:
    *   A custom `_timed` context manager allows for real-time performance monitoring of critical compute blocks.

### 2.3 User Experience
*   **Dark "Deep Space" Theme**: Custom CSS (`styles.py`) overrides default Streamlit styles with a glassmorphic, dark-mode interface suitable for long-term data analysis.
*   **Session State Persistence**: Critical data objects are persisted in `st.session_state`, ensuring that user interactions (zooming, tab switching) do not trigger expensive data re-loads.

---

## 3. Core Capabilities & Tasks

### 3.1 Data Management
*   **Universal Loader**: Fetches **FGM** (Fluxgate Magnetometer) and **FPI** (Fast Plasma Investigation) data.
*   **Coordinate Systems**:
    *   **GSE/GSM**: Standard geocentric coordinates.
    *   **LMN (Boundary Normal)**: Implements **Minimum Variance Analysis (MVA)** via `numpy.linalg.eigh` to dynamically rotate data into the eigenbasis of the magnetic field covariance matrix ($B_L, B_M, B_N$). This is critical for identifying reconnection layers.

### 3.2 Physics Modules (`physics.py`)
*   **Spectral Analysis**:
    *   **PSD**: Computes Power Spectral Density using Welch's method.
    *   **Power Law Fits**: Automatically fits spectral indices ($\alpha$) to the inertial range to test Kolmogorov (-5/3) vs. Kraichnan (-3/2) turbulence theories.
*   **Statistical Mechanics**:
    *   **PDF**: Computes Probability Density Functions using histograms and Kernel Density Estimation (KDE).
    *   **Moments**: Real-time calculation of Mean, Variance, Skewness, and Kurtosis.
*   **Intermittency**:
    *   **PVI (Partial Variance of Increments)**: Detects coherent structures (current sheets) by normalizing magnetic field increments lag $\tau$:
      $$ PVI(t) = \frac{|\Delta B(t, \tau)|}{\sqrt{\langle |\Delta B(t, \tau)|^2 \rangle}} $$

---

## 4. Plans for Extension (Roadmap)

Based on the current architecture and the scientific goals of the mission, the following extensions are planned:

### 4.1 Analysis in Scale (Fluctuations) (Priority)
To deeply understand the multifractal nature of plasma turbulence, the app will be extended to analyze fluctuations across multiple temporal scales ($\tau$).

*   **Structure Functions**:
    *   Implementation of higher-order structure functions: $S_q(\tau) = \langle |B(t+\tau) - B(t)|^q \rangle$.
    *   Calculation of scaling exponents $\zeta(q)$ to quantify multifractality and test Intermittent Turbulence Models (e.g., Log-Poisson).
*   **Scale-Dependent Flatness**:
    *   Plotting Kurtosis (Flatness) vs. Scale $\tau$.
    *   **Scientific Goal**: To observe the transition from Gaussian statistics at large scales (MHD) to non-Gaussian, intermittent statistics at kinetic scales.
*   **PDF Rescaling**:
    *   Collapsing PDFs of fluctuations $\delta B_\tau$ from different scales onto a single master curve to test self-similarity (or violation thereof).

### 4.2 Orbit & Field Modeling
*   **Trajectory Visualization**: 3D interactive plots of the MMS tetrahedral formation to visualize spacecraft separation and orientation relative to the magnetopause.
*   **Tsyganenko Models**:
    *   Integration of `geopack`/`pyts` to compute external magnetic field models (T96, T01).
    *   **Residual Analysis**: Subtracting model fields from observed data ($\Delta B = B_{obs} - B_{model}$) to isolate local perturbations caused by reconnection currents.

### 4.3 Machine Learning Integration
*   **Event Classification**: Integrating `scikit-learn` or `pytorch` models to classify plasma regions (Magnetosphere, Magnetosheath, Solar Wind) based on ($T_e, T_i, N_e, |B|$).
*   **Automated Catalyst**: A "Find Event" button that scans loaded data for high-PVI structures or specific spectral signatures.
