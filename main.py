"""
MMS Turbulence Analysis Suite
==============================
Kinetic scale time series processing for space plasma physics.
"""

import streamlit as st
import time
from contextlib import contextmanager

# MUST be first Streamlit command
st.set_page_config(
    page_title="MMS Turbulence Laboratory",
    page_icon="assets/favicon.png",
    layout="wide",
    initial_sidebar_state="expanded"
)




import io
import numpy as np
import pandas as pd

# Local imports
from styles import apply_custom_css
from utils import (
    CDFLoader, extract_component, 
    get_component_label, VariableMetadata
)
from physics import compute_psd_welch, compute_statistics, compute_pvi


from plots import plot_time_series, create_psd_plot, create_pdf_plot, PLOTLY_CONFIG, PSD_CONFIG

# ============================================================================
# Utilities
# ============================================================================

@contextmanager
def _timed(label: str, enabled: bool, container=None):
    """Simple timing helper for optional telemetry."""
    if not enabled:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        target = container if container is not None else st
        target.caption(f"Timing: {label} {elapsed:.2f}s")

def _subsample_df(df, target_pts: int):
    """Return ~target_pts rows for display, keeping each bucket's min and max.

    Plain decimation drops spikes that fall between kept samples, which hides
    exactly the thin current sheets this app looks for. Here every column's
    minimum and maximum in each time bucket is kept, so the plotted envelope
    matches the full-resolution data at any zoom level.
    """
    n = len(df)
    if target_pts <= 0 or n <= target_pts:
        return df
    cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    n_buckets = max(1, target_pts // (2 * max(1, len(cols))))
    size = int(np.ceil(n / n_buckets))

    keep = [np.array([0, n - 1])]
    starts = np.arange(n_buckets) * size
    # One padded buffer per column, in the column's own dtype: converting the
    # whole frame to float64 would cost ~280 MB for an 8.8M-sample burst set.
    for c in cols:
        col = df[c].to_numpy()
        if col.dtype.kind != 'f':
            col = col.astype(np.float64)
        nan = np.isnan(col)
        buf = np.empty(n_buckets * size, dtype=col.dtype)
        buf[:n] = col
        buf[:n][nan] = np.inf
        buf[n:] = np.inf
        keep.append(starts + buf.reshape(n_buckets, size).argmin(axis=1))
        buf[:n][nan] = -np.inf
        buf[n:] = -np.inf
        keep.append(starts + buf.reshape(n_buckets, size).argmax(axis=1))
    idx = np.unique(np.clip(np.concatenate(keep), 0, n - 1))
    return df.iloc[idx]


# ============================================================================
# Mission Info Dialog
# ============================================================================

@st.dialog("MMS mission", width="large")
def view_mission_modal():
    """MMS mission details. Styles live in styles.py, diagrams in mission_svg.py."""
    from mission_svg import orbit_svg, formation_svg

    st.markdown("""
    <p class="mission-lede">
        NASA's Magnetospheric Multiscale mission studies <strong>magnetic reconnection</strong>, the process
        that converts magnetic energy into particle energy and heat. Four identical spacecraft, launched on
        13 March 2015, fly close enough to resolve the electron diffusion region at its own scale.
    </p>
    """, unsafe_allow_html=True)

    figures = [
        ("4", "", "Identical spacecraft in a tetrahedron"),
        ("7", "km", "Closest spacing flown, 2016"),
        ("30", "ms", "Electron distributions, FPI burst"),
        ("8192", "/s", "Field samples, SCM and EDP burst"),
    ]
    for col, (value, unit, label) in zip(st.columns(4), figures):
        unit_html = f'<span class="unit">{unit}</span>' if unit else ""
        col.markdown(
            f'<div class="mission-figure"><div class="value">{value}{unit_html}</div>'
            f'<div class="label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(f"""
    <div class="mission-diagrams">
        <figure class="mission-section">
            <h4>Orbit</h4>
            {orbit_svg()}
            <figcaption>Elliptical orbit at 28° inclination, perigee 1.2 R<sub>E</sub>. Phase 1 crossed the dayside
            magnetopause; phase 2 raised apogee into the magnetotail. Distances to scale.</figcaption>
        </figure>
        <figure class="mission-section">
            <h4>Formation</h4>
            {formation_svg()}
            <figcaption>The tetrahedron is resized for each science phase. Spin-stabilized at 3 rpm,
            so survey particle data come once per spin or faster.</figcaption>
        </figure>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h4>Instruments in this app</h4>
        <table class="mission-table">
            <thead><tr><th>Instrument</th><th>Measures</th><th>Survey</th><th>Burst</th></tr></thead>
            <tbody>
                <tr><td>FGM</td><td>DC magnetic field</td><td>8 to 16 /s</td><td>128 /s</td></tr>
                <tr><td>SCM</td><td>AC magnetic field, waves</td><td>32 /s</td><td>8192 /s</td></tr>
                <tr><td>FSM</td><td>FGM and SCM merged, DC to kHz (L3)</td><td></td><td>8192 /s</td></tr>
                <tr><td>EDP</td><td>Electric field, spacecraft potential</td><td>32 /s</td><td>8192 /s</td></tr>
                <tr><td>EDI</td><td>Electric field and E×B drift from electron beams</td><td>sparse</td><td>sparse</td></tr>
                <tr><td>FPI</td><td>Ion and electron moments and spectra, 10 eV to 30 keV</td><td>4.5 s</td><td>150 / 30 ms</td></tr>
                <tr><td>HPCA</td><td>Ion composition H⁺, He⁺, He⁺⁺, O⁺, 1 eV to 40 keV</td><td>10 s</td><td>10 s</td></tr>
                <tr><td>FEEPS</td><td>Energetic electrons and ions, tens to hundreds of keV</td><td>2.5 s</td><td>0.3 s</td></tr>
                <tr><td>EIS</td><td>Energetic ion composition by time of flight</td><td>2.5 s</td><td>0.6 s</td></tr>
                <tr><td>MEC</td><td>Position, velocity, field-model coordinates</td><td>30 s</td><td></td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h4>Science objectives</h4>
        <ul class="grid-2">
            <li><strong>Reconnection physics</strong> What starts and stops it, and how field lines break and reconnect</li>
            <li><strong>Particle acceleration</strong> How particles are heated and accelerated to high energies</li>
            <li><strong>Turbulence</strong> The role of turbulence in reconnection, and reconnection inside turbulence</li>
            <li><strong>Diffusion region</strong> The structure of the electron diffusion region (EDR)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Each entry is a peer-reviewed MMS result; links resolve via DOI.
    st.markdown("""
    <div class="mission-section" style="margin-top:16px">
        <h4>Selected MMS results</h4>
        <ul class="grid-2">
            <li><strong>Electron-only reconnection</strong> Reconnection in the turbulent magnetosheath without ion coupling, with super-Alfvénic electron jets.
                <a href="https://doi.org/10.1038/s41586-018-0091-5" target="_blank">Phan et al. 2018, Nature</a></li>
            <li><strong>Turbulence-driven reconnection</strong> 256 reconnection events in 60 magnetosheath turbulence intervals; electron-only events dominate when the correlation length is ≲ 20 d<sub>i</sub>.
                <a href="https://doi.org/10.1063/5.0071106" target="_blank">Stawarz et al. 2022, Phys. Plasmas</a></li>
            <li><strong>Cold ions at the magnetopause</strong> Cold ions of ionospheric origin reduce the Hall current and Hall electric field in magnetopause reconnection.
                <a href="https://doi.org/10.1029/2018GL079051" target="_blank">Toledo-Redondo et al. 2018, GRL</a></li>
            <li><strong>Anomalous electric field in the EDR</strong> In 13 magnetotail EDRs, electromagnetic anomalous viscosity supplies up to ~20% of the reconnection electric field, typically under 5%.
                <a href="https://doi.org/10.1038/s41467-025-65535-z" target="_blank">Zhong et al. 2025, Nat. Commun.</a></li>
            <li><strong>Machine-learning EDR search</strong> A neural network trained on 32 known dayside EDRs found 18 new candidates in phase 1a data.
                <a href="https://doi.org/10.1029/2020EA001530" target="_blank">Lenouvel et al. 2021, Earth Space Sci.</a></li>
            <li><strong>Flux ropes in the magnetotail</strong> Automated survey of 2017 to 2022: 181 ion-scale flux ropes and 263 magnetic loops, sized near the ion gyroradius.
                <a href="https://doi.org/10.1029/2023JA032231" target="_blank">Smith et al. 2024, JGR</a></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Close", width="stretch"):
        st.rerun()



# ============================================================================
# Cached Functions
# ============================================================================

def _stats_table_html(stats, n_nan: int) -> str:
    """Statistics as a two-column table: labels left, mono figures right."""
    rows = [
        ("Mean", f"{stats.mean:.4g}"),
        ("Median", f"{stats.median:.4g}"),
        ("Std dev", f"{stats.std:.4g}"),
        ("Variance", f"{stats.variance:.4g}"),
        ("Skewness", f"{stats.skewness:.3f}"),
        ("Excess kurtosis", f"{stats.kurtosis:.3f}"),
        ("Flatness", f"{stats.kurtosis + 3:.3f}"),
        ("Min", f"{stats.min_val:.4g}"),
        ("Max", f"{stats.max_val:.4g}"),
        ("Samples", f"{stats.n_samples:,}"),
        ("NaN", f"{n_nan:,}"),
    ]
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"<table class='lab-stats'>{body}</table>"


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def cached_psd(data, time_data, fs_override: float = 0.0):
    data_arr = np.asarray(data)
    time_arr = np.asarray(time_data, dtype='datetime64[ns]')
    fs = fs_override if fs_override and fs_override > 0 else None
    return compute_psd_welch(data_arr, time_arr, fs_override=fs)

@st.cache_data(show_spinner=False, ttl=3600, max_entries=128)
def cached_stats(data):
    return compute_statistics(np.asarray(data))



# ============================================================================
# Main Application
# ============================================================================

# Instrument choices, rates, datatypes and variables live in catalog.py
from catalog import INSTRUMENTS, SPECIES_LABELS, RATE_LABELS, coords_for, quantities_for, resolve



@st.cache_data(show_spinner=False, ttl=3600)
def _latest_public_date(probe, instrument, rate, level, descriptor):
    """Newest public file date for a product, from the MMS SDC (checked hourly)."""
    from downloader import sdc_latest_date
    try:
        return sdc_latest_date(probe, instrument, rate, level, descriptor)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=600)
def _files_in_window(probe, instrument, rate, level, descriptor, start, end):
    from downloader import sdc_files_in_window
    try:
        return sdc_files_in_window(probe, instrument, rate, level, descriptor, start, end)
    except Exception:
        return None


def _sync_end_date():
    """Moving the start date moves the end date to the same day."""
    st.session_state["end_date"] = st.session_state["start_date"]


def _time_range_inputs(latest: str = None):
    """Start/end date and time inputs; returns (start_dt, end_dt)."""
    from datetime import date, time as dtime, datetime, timedelta
    first_day = date(2015, 9, 1)
    today = date.today()
    if "start_date" not in st.session_state:
        try:
            default = datetime.strptime(latest, "%Y-%m-%d").date() if latest else today - timedelta(days=40)
        except ValueError:
            default = today - timedelta(days=40)
        st.session_state["start_date"] = default
        st.session_state["end_date"] = default
        st.session_state["start_time"] = dtime(12, 0)
        st.session_state["end_time"] = dtime(12, 30)

    t1, t2, t3, t4 = st.columns(4)
    t1.date_input("Start date", key="start_date", min_value=first_day, max_value=today,
                  format="YYYY-MM-DD", on_change=_sync_end_date)
    t2.time_input("Start time (UTC)", key="start_time", step=60)
    t3.date_input("End date", key="end_date", min_value=first_day, max_value=today, format="YYYY-MM-DD")
    t4.time_input("End time (UTC)", key="end_time", step=60)
    start = datetime.combine(st.session_state["start_date"], st.session_state["start_time"])
    end = datetime.combine(st.session_state["end_date"], st.session_state["end_time"])
    return start, end


def _duration_text(start, end) -> str:
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        return ""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return " ".join(p for p in (f"{h} h" if h else "", f"{m} min" if m else "", f"{s} s" if s else "") if p)


def _step(number: int, title: str):
    st.markdown(f"<div class='form-step'><span class='form-step-n'>{number}</span>{title}</div>",
                unsafe_allow_html=True)


def render_data_loader():
    """Main page: what the app does, then the data form."""
    st.markdown("## MMS Turbulence Lab")
    st.markdown(
        "<p class='lede'>Load magnetic field, electric field and particle data from NASA's "
        "Magnetospheric Multiscale mission, then study it with spectra, PDFs and PVI. "
        "Data come from the MMS Science Data Center and CDAWeb.</p>",
        unsafe_allow_html=True,
    )

    mode = st.segmented_control(
        "Start with", ["Load MMS data", "Plot orbits", "Upload CDF files"],
        default="Load MMS data", key="start_mode", label_visibility="collapsed",
    ) or "Load MMS data"

    if mode == "Load MMS data":
        render_nasa_download_form()
    elif mode == "Plot orbits":
        render_orbit_form()
    else:
        render_upload_form()

    st.markdown(
        """
        <div class="ack">
            This work relies on the efforts of the whole MMS team, including instrument development,
            science operations and the Science Data Center at the University of Colorado.
            <a href="https://doi.org/10.1007/s11214-015-0164-9" target="_blank">Burch et al. 2016, Space Sci. Rev.</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_nasa_download_form():
    """Three steps: instrument, product, time range. Options come from catalog.py."""
    try:
        from downloader import check_cdasws_available
        if not check_cdasws_available():
            raise ImportError
    except ImportError:
        st.error("Required modules are missing. Run `pip install cdasws cdflib`")
        return

    # --- 1. Instrument -------------------------------------------------------
    _step(1, "Instrument and spacecraft")
    c_inst, c_probe = st.columns([3, 1])
    with c_inst:
        inst_key = st.selectbox(
            "Instrument", list(INSTRUMENTS), key="inst_key",
            format_func=lambda k: INSTRUMENTS[k].name,
        )
    inst = INSTRUMENTS[inst_key]
    with c_probe:
        probe = st.selectbox("Spacecraft", ["1", "2", "3", "4"], key="probe",
                             format_func=lambda p: f"MMS{p}",
                             help="The four spacecraft fly in a tetrahedron, typically 10 to 160 km apart")
    st.caption(inst.desc)

    # --- 2. Product ----------------------------------------------------------
    _step(2, "Data product")
    rates = list(inst.rates)
    n_slots = (1 + (inst_key == 'fpi' or any(len(v) > 1 for v in inst.rates.values()))
               + any(len(q) > 1 for q in inst.quantities.values())
               + any(len(v) > 1 for v in inst.species.values())
               + any(len(c) > 1 for c in inst.coords.values()))
    cols = st.columns(max(n_slots, 3))
    with cols[0]:
        rate = st.selectbox("Data rate", rates, key=f"rate_{inst_key}",
                            format_func=lambda r: RATE_LABELS.get(r, r.upper()),
                            help=inst.rate_help or None)
    datatypes = inst.rates[rate]
    col_i = 1
    datatype = datatypes[0]
    if inst_key == 'fpi':
        with cols[col_i]:
            datatype = st.selectbox(
                "Species", [''] + datatypes, key="fpi_species",
                format_func=lambda d: {'': 'Ions and electrons', 'dis-moms': 'Ions (DIS)',
                                       'des-moms': 'Electrons (DES)'}[d],
                help=inst.datatype_help or None)
        col_i += 1
    elif len(datatypes) > 1:
        with cols[col_i]:
            datatype = st.selectbox("Datatype", datatypes, key=f"dt_{inst_key}_{rate}",
                                    format_func=str.upper, help=inst.datatype_help or None)
        col_i += 1

    quantities = quantities_for(inst, datatype or 'dis-moms')
    quantity = quantities[0] if quantities else ''
    if len(quantities) > 1:
        with cols[col_i]:
            quantity = st.selectbox("Quantity", quantities, key=f"q_{inst_key}_{datatype}")
        col_i += 1

    species_opts = inst.species.get(datatype, [])
    species = species_opts[0] if species_opts else ''
    if len(species_opts) > 1:
        with cols[col_i]:
            species = st.selectbox("Species", species_opts, key=f"sp_{inst_key}_{datatype}",
                                   format_func=lambda s: SPECIES_LABELS.get(s, s))
        col_i += 1

    coord_opts = coords_for(inst, quantity)
    coord = coord_opts[0] if coord_opts else ''
    if len(coord_opts) > 1 and col_i < len(cols):
        with cols[col_i]:
            coord = st.selectbox(
                "Coordinates", coord_opts, key=f"c_{inst_key}_{quantity}", format_func=str.upper,
                help="GSE: X to the Sun, Z to ecliptic north. GSM: X to the Sun, Z along the dipole. "
                     "DSL/DBCS: spacecraft spin frames. LMN: minimum variance frame computed from this interval.")

    descriptor = datatype or ('dis-moms' if inst_key == 'fpi' else None)
    sdc_id = inst.sdc_id or inst.key
    level = inst.level
    file_stem = "_".join(p for p in (f"mms{probe}", sdc_id, rate, level, descriptor or "") if p)
    latest = _latest_public_date(probe, sdc_id, rate, level, descriptor)
    st.caption(
        f"Files `{file_stem}` · level {level.upper()} (the public science level)"
        + (f" · newest public file {latest}" if latest else "")
    )

    # --- 3. Time range -------------------------------------------------------
    _step(3, "Time range")
    start, end = _time_range_inputs(latest)
    notes = []
    duration = _duration_text(start, end)
    if end <= start:
        st.error("The end must be after the start")
    else:
        notes.append(f"Duration {duration}")
        if latest and start.strftime("%Y-%m-%d") > latest:
            notes.append(f"no public {inst.short} {rate.upper()} data after {latest} yet")
        else:
            tags = _files_in_window(probe, sdc_id, rate, level, descriptor, start, end)
            if tags is not None:
                if not tags:
                    notes.append("no files cover this window")
                elif rate == 'brst':
                    times = ", ".join(t[11:16] for t in tags[:6]) + (" …" if len(tags) > 6 else "")
                    notes.append(f"{len(tags)} burst segment{'s' if len(tags) != 1 else ''} in this window, starting {times}")
        st.caption(" · ".join(notes))

    if st.button(f"Load {inst.short} data", type="primary", width="stretch", disabled=end <= start):
        trange = [start.strftime('%Y-%m-%d %H:%M:%S'), end.strftime('%Y-%m-%d %H:%M:%S')]
        with st.spinner(f"Downloading MMS{probe} {inst.short} data"):
            try:
                from downloader import load_mms_universal, load_products
                with _timed("Download", st.session_state.get("perf_telemetry", False)):
                    if inst_key == 'fgm':
                        datasets = load_mms_universal(instrument='fgm', trange=trange, probe=probe,
                                                      data_rate=rate, level=level, coord=coord or 'gse')
                        for df in datasets.values():
                            df.attrs.update(kind='vector', label='B', unit='nT', coord=coord.upper())
                    else:
                        datasets = load_products(
                            resolve(inst_key, probe, rate, datatype, quantity, species, coord or 'gse'), trange)
                st.session_state.data = datasets
                st.session_state.data_loaded = True
                st.session_state.subsample_cache = {}
                first = next(iter(datasets.values()))
                st.session_state.download_info = {
                    'probe': probe, 'data_rate': rate, 'level': level,
                    'coord': first.attrs.get('coord') or (coord or '').upper(),
                    'datatype': datatype or '', 'quantity': quantity, 'species': species,
                    'trange': trange, 'instrument': inst.short,
                    'sdc': ([dict(probe=probe, instrument='fgm', rate=rate, level=level, descriptor=None)]
                            if inst_key == 'fgm' else
                            [p.sdc for p in resolve(inst_key, probe, rate, datatype, quantity, species, coord or 'gse')]),
                    'source': ", ".join(sorted({v.attrs.get('source') for v in datasets.values()
                                                if v.attrs.get('source')})),
                }
                st.rerun()
            except Exception as e:
                st.error(f"Download failed. {e}")
                if rate == 'brst':
                    st.caption("Burst data exist only for selected intervals. The caption above the button "
                               "lists the burst segments for this window.")
    st.markdown("<div class='form-note'>Data stay in this session until you export them</div>",
                unsafe_allow_html=True)


def render_orbit_form():
    """Orbit projections of the four spacecraft from MEC ephemeris."""
    _step(1, "Projection")
    c1, c2 = st.columns(2)
    plane = c1.selectbox("Projection plane", ['XY', 'XZ', 'YZ'], index=0)
    coord_sys = c2.selectbox("Coordinates", ['GSE', 'GSM', 'SM', 'GEO'], index=0)
    probes = st.multiselect("Spacecraft", [1, 2, 3, 4], default=[1, 2, 3, 4],
                            format_func=lambda p: f"MMS{p}")
    _step(2, "Time range")
    latest = _latest_public_date('1', 'mec', 'srvy', 'l2', 'epht89q')
    start, end = _time_range_inputs(latest)
    if latest:
        st.caption(f"Ephemeris (MEC) available to {latest}")
    if st.button("Plot orbits", type="primary", width="stretch", disabled=end <= start):
        if not probes:
            st.error("Select at least one spacecraft")
            return
        trange = [start.strftime('%Y-%m-%d %H:%M:%S'), end.strftime('%Y-%m-%d %H:%M:%S')]
        with st.spinner("Loading ephemeris"):
            try:
                from plots import plot_mms_orbit_wrapper
                fig = plot_mms_orbit_wrapper(trange=trange, probes=probes,
                                             plane=plane.lower(), coord=coord_sys.lower())
                if fig:
                    st.pyplot(fig)
            except Exception as e:
                st.error(f"Orbit plot failed. {e}")


def render_upload_form():
    """Render the CDF file upload form."""
    
    st.markdown("### Upload CDF file")
    
    uploaded_file = st.file_uploader(
        "Drop your .CDF file here",
        type=['cdf'],
        help="Upload a CDF file from the MMS mission or other space physics data sources."
    )
    
    if uploaded_file is not None:
        try:
            loader = CDFLoader.from_uploaded_file(uploaded_file)
            time_data = loader.get_time_data()
            
            if time_data is None:
                st.error("No time variable found in the CDF file.")
                return
            
            # Store in session state
            st.session_state.data = {'CDF': loader}
            st.session_state.data_loaded = True
            st.session_state.upload_info = {
                'filename': uploaded_file.name,
                'loader': loader
            }
            
            st.success(f"Loaded: {uploaded_file.name}")
            st.rerun()
            
        except Exception as e:
            st.error(f"Error loading file: {e}")


def render_sidebar():
    """Render the sidebar with global controls and analysis navigation."""
    
    with st.sidebar:
        # Load new data button (only after data is loaded / sub-pages)
        data_loaded = st.session_state.get('data_loaded', False)
        if data_loaded:
            if st.button("Load new data", width="stretch"):
                st.session_state.data = None
                st.session_state.data_loaded = False
                st.session_state.download_info = {}
                st.session_state.upload_info = {}
                st.rerun()
        
        # Mission Info Button - opens modal
        if st.button("Mission info", width="stretch", help="About the MMS mission"):
            view_mission_modal()
        
        st.markdown("### Display")
        st.checkbox(
            "Performance telemetry",
            value=st.session_state.get("perf_telemetry", False),
            key="perf_telemetry",
            help="Show timing captions for downloads and computations."
        )
        
        # Dynamic subsample control based on loaded data
        data = st.session_state.get('data', None)
        
        if data_loaded and data:
            # Safely calculate total length - only count pandas DataFrames
            import pandas as pd
            total_len = 0
            for item in data.values():
                if isinstance(item, pd.DataFrame):
                    total_len += len(item)
                elif hasattr(item, 'get_time_data'):
                    # CDFLoader - get length from time data
                    try:
                        time_data = item.get_time_data()
                        if time_data is not None:
                            total_len += len(time_data)
                    except Exception:
                        pass
            max_pts = max(1000, total_len) if total_len > 0 else 100000
            default_pts = min(30000, total_len) if total_len > 0 else 30000
        else:
            max_pts = 100000
            default_pts = 30000
            total_len = 0
        
        # Keep total length in session state for callbacks
        st.session_state["total_len"] = total_len

        # Detect data change and Force Update to 20%
        # If total_len changed (new data loaded), reset the subsample points to 20%
        last_len = st.session_state.get("last_total_len", 0)
        if total_len > 0 and total_len != last_len:
            st.session_state["last_total_len"] = total_len
            # Reset to 20%
            target_pts = int(total_len * 0.20)
            target_pts = max(100, min(target_pts, 100000)) # Clamp
            st.session_state["subsample_pts"] = target_pts
            st.session_state["subsample_pct"] = 20
        
        # Also init if missing
        if "last_total_len" not in st.session_state and total_len > 0:
             st.session_state["last_total_len"] = total_len

        # Single number input for subsample control
        min_pts = 100  # Allow smaller datasets
        # Calculate safe default based on requested 20%
        target_default_pts = int(total_len * 0.20) if total_len > 0 else 15000
        safe_default = max(min_pts, min(target_default_pts, max_pts))

        # Sync callbacks between percent slider and absolute points
        def _update_pts_from_pct():
            total = st.session_state.get("total_len", 0)
            pct = st.session_state.get("subsample_pct", 100)
            if total > 0:
                pts = int(total * (pct / 100.0))
                pts = max(min_pts, min(max_pts, pts))
                st.session_state["subsample_pts"] = pts

        def _update_pct_from_pts():
            total = st.session_state.get("total_len", 0)
            pts = st.session_state.get("subsample_pts", safe_default)
            if total > 0:
                pct = int(round((pts / total) * 100))
                pct = max(1, min(100, pct))
                st.session_state["subsample_pct"] = pct

        # Initialize percent if missing (set before widget creation to avoid warnings)
        if "subsample_pct" not in st.session_state:
            if total_len > 0:
                # Default to 20% or calculated, user asked for 20%.
                # The logic below calculated percentage based on safe_default. 
                # If safe_default is 10000 and total 100000, then 10%.
                # User wants 20% default.
                st.session_state["subsample_pct"] = 20
            else:
                st.session_state["subsample_pct"] = 20

        # Percent slider control
        st.slider(
            "Subsample (%)",
            min_value=1,
            max_value=100,
            step=1,
            disabled=(total_len == 0),
            key="subsample_pct",
            on_change=_update_pts_from_pct
        )

        subsample_pts = st.number_input(
            "Subsample points",
            min_value=min_pts,
            max_value=max_pts,
            value=safe_default,
            step=1000,
            key="subsample_pts",
            on_change=_update_pct_from_pts
        )
        
        # Explanation text
        st.markdown(
            "<div class='lab-note'>"
            "Large datasets are subsampled for display. A higher value gives finer "
            "resolution and uses more memory."
            "</div>",
            unsafe_allow_html=True
        )
        
        st.divider()
        
        # Time Context Section (show duration from download info)
        info = st.session_state.get('download_info', {})
        trange = info.get('trange', None)
        if trange and len(trange) == 2:
            try:
                from datetime import datetime
                start_dt = datetime.strptime(trange[0], '%Y-%m-%d %H:%M:%S')
                end_dt = datetime.strptime(trange[1], '%Y-%m-%d %H:%M:%S')
                duration = end_dt - start_dt
                hours, remainder = divmod(duration.seconds, 3600)
                minutes, seconds = divmod(remainder, 60)
                if duration.days > 0:
                    duration_str = f"{duration.days}d {hours}h {minutes}m"
                elif hours > 0:
                    duration_str = f"{hours}h {minutes}m {seconds}s"
                else:
                    duration_str = f"{minutes}m {seconds}s"
                st.caption(f"Interval length `{duration_str}`")
            except:
                pass
        

        
        # Analysis mode navigation
        st.markdown("### Analysis mode")
        
        if data_loaded:
            analysis_mode = st.sidebar.radio(
                "Analysis mode",
                ["Time Series", "Power Spectral Density", "PDF & Moments", "Partial Variance of Increments (PVI)", "Summary"],
                label_visibility="collapsed",
                key="analysis_mode"
            )
        else:
            st.caption("Load data to enable analysis.")
            analysis_mode = None
        
            # no divider here

        
        # Data Export section (only when data is loaded)
        if data_loaded and data:
            st.markdown("### Export data")
            
            dataset_keys = list(data.keys())
            if len(dataset_keys) == 1:
                export_dataset = dataset_keys[0]

            else:
                export_dataset = st.selectbox("Dataset", dataset_keys, key="export_dataset")
            export_format = st.selectbox(
                "Format", 
                ["CSV (.csv)", "Text (.txt)", "CDF (.cdf)"],
                key="export_format"
            )
            
            df = data.get(export_dataset)
            if df is not None and hasattr(df, 'to_csv'):
                # Files are built only when the button is clicked (callable data),
                # not on every rerun of the page.
                def _export_text(sep):
                    # Rename via a header list instead of copying the frame
                    header = [str(col).replace('_', '') for col in df.columns]
                    if big:
                        # Plain text for millions of rows would need ~600 MB in
                        # memory; gzip streams and is about 3x smaller.
                        buf = io.BytesIO()
                        df.to_csv(buf, sep=sep, index=True, header=header,
                                  compression={'method': 'gzip', 'compresslevel': 1})
                        return buf.getvalue()
                    return df.to_csv(sep=sep, index=True, header=header)

                big = len(df) > 1_000_000
                gz = ".gz" if big else ""
                if big and "CDF" not in export_format:
                    st.caption(f"{len(df):,} rows: exported gzip-compressed")
                if "CSV" in export_format:
                    st.download_button(
                        label="Download CSV",
                        data=lambda: _export_text(','),
                        file_name=f"mms_{export_dataset.lower()}_data.csv{gz}",
                        mime="application/gzip" if big else "text/csv",
                        width="stretch"
                    )
                elif "Text" in export_format:
                    st.download_button(
                        label="Download TXT",
                        data=lambda: _export_text('\t'),
                        file_name=f"mms_{export_dataset.lower()}_data.txt{gz}",
                        mime="application/gzip" if big else "text/plain",
                        width="stretch"
                    )
                else:
                    # The original SDC files behind the dataset, fetched on request
                    # (usually already in the file cache). One CDF or a zip of several.
                    dl_info = dict(st.session_state.get("download_info", {}))
                    export_key = repr(sorted(dl_info.items()))
                    prepared = st.session_state.get("cdf_export")
                    if not prepared or prepared.get("key") != export_key:
                        if st.button("Prepare CDF", width="stretch"):
                            try:
                                from downloader import export_sdc_files
                                with st.spinner("Collecting the CDF files"):
                                    cdf_path, cdf_name = export_sdc_files(dl_info.get('sdc', []), dl_info['trange'])
                                with open(cdf_path, "rb") as f:
                                    st.session_state["cdf_export"] = {
                                        "key": export_key, "name": cdf_name, "bytes": f.read()
                                    }
                                st.rerun()
                            except Exception as e:
                                st.error(f"CDF export failed: {e}")
                    else:
                        st.download_button(
                            label=f"Download {prepared['name']}",
                            data=prepared["bytes"],
                            file_name=prepared["name"],
                            mime="application/octet-stream",
                            width="stretch"
                        )
            
            # No bottom divider

    return analysis_mode, subsample_pts




def render_analysis(analysis_mode: str, subsample_pts: int):
    """Render the selected analysis view."""
    
    data = st.session_state.get('data', {})
    info = st.session_state.get('download_info', {})
    
    if not data:
        st.warning("No data loaded")
        return
    
    if analysis_mode == "Time Series":
        render_time_series_analysis(data, info, subsample_pts)
    elif analysis_mode == "Power Spectral Density":
        render_psd_analysis(data, info, subsample_pts)
    elif analysis_mode == "PDF & Moments":
        render_pdf_analysis(data, info, subsample_pts)
    elif analysis_mode == "Partial Variance of Increments (PVI)":
        render_pvi_analysis(data, info, subsample_pts)
    elif analysis_mode == "Summary":
        render_summary_analysis(data, info, subsample_pts)



def _interval_title(probe, label, coord, index) -> str:
    start_dt, end_dt = index[0], index[-1]
    if start_dt.date() == end_dt.date():
        parts = (f"MMS {probe}", label, coord, start_dt.strftime('%d %B %Y'),
                 f"{start_dt.strftime('%H:%M:%S')} – {end_dt.strftime('%H:%M:%S')}")
    else:
        parts = (f"MMS {probe}", label, coord,
                 f"{start_dt.strftime('%d %b %Y %H:%M')} – {end_dt.strftime('%d %b %Y %H:%M')}")
    return " | ".join(p for p in parts if p)


def _render_spectrogram(key, df, info):
    """Energy-time spectrogram for particle instruments (FEEPS, EIS, FPI, HPCA)."""
    from plots import plot_spectrogram, PLOTLY_CONFIG
    probe = info.get('probe', '?')
    unit = df.attrs.get('unit', '')
    title = _interval_title(probe, key, '', df.index)
    fig = plot_spectrogram(df, title=title, unit=unit,
                           energy_unit=df.attrs.get('energy_unit', 'keV'),
                           label=df.attrs.get('label', 'Flux'))
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    dt = np.median(np.diff(df.index.values[:10_000]).astype('int64')) / 1e9 if len(df) > 1 else float('nan')
    note = ""
    if key.startswith(('FEEPS', 'EIS')):
        note = (" · omnidirectional: median over the working telescopes, robust to a bad eye" +
                ("; highest (integral) channel removed; no flat-field correction" if key.startswith('FEEPS') else ""))
    elif key.startswith('HPCA'):
        note = " · mean over the 16 polar anodes"
    st.caption(f"{len(df):,} spectra × {df.shape[1]} energy channels · cadence ≈ {dt:.3g} s · "
               f"colour is log₁₀ {df.attrs.get('label', 'flux')} [{unit}]{note}")
    st.caption("PSD, PDF and Summary pages treat each energy channel as a variable")


def _psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"({unit})²/Hz" if any(ch in unit for ch in "/ ") else f"{unit}²/Hz"


def _unit_of(key, df) -> str:
    """Physical unit of a dataset: set by the loader, else inferred from its name."""
    unit = getattr(df, 'attrs', {}).get('unit')
    if unit:
        return unit
    k = str(key).upper()
    if k.startswith(('FGM', 'SCM', 'FSM')):
        return 'nT'
    if k.startswith(('EDP', 'EDI')):
        return 'mV/m'
    if k.startswith(('DIS', 'DES')):
        return 'km/s'
    return ''


def render_time_series_analysis(datasets: dict, info: dict, subsample_pts: int):
    """Render Time Series Inspector view with Unified Publication Style."""
    from plots import plot_time_series, PLOTLY_CONFIG
    
    probe = info.get('probe', '?')
    coord = info.get('coord', 'GSE').upper()
    
    for key, df in datasets.items():
        # Skip CDFLoader objects (they're handled separately)
        if hasattr(df, 'get_time_data') and not hasattr(df, 'columns'):
            continue
        if df is None:
            continue
        # Use DataFrame.empty for pandas check
        if hasattr(df, 'empty') and df.empty:
            continue
        
        # --- Metadata: from the loader when present, else from the dataset name ---
        key_upper = key.upper()
        kind = df.attrs.get('kind')
        if kind == 'spectrogram':
            _render_spectrogram(key, df, info)
            continue
        cols = [str(c).lower() for c in df.columns]
        
        # Default
        meta = {'label': key, 'unit': '', 'type': 'scalar'}
        
        if any(x in key_upper for x in ['FGM', 'SCM', 'FSM']):
             meta = {'label': 'B', 'unit': '[nT]', 'type': 'vector'}
             
        elif any(x in key_upper for x in ['EDP', 'EDI']):
             meta = {'label': 'E', 'unit': '[mV/m]', 'type': 'vector'}
             
        elif any(x in key_upper for x in ['MEC', 'STATE']):
             meta = {'label': 'R', 'unit': '[km]', 'type': 'vector'}
             
        elif any(x in key_upper for x in ['FPI', 'DIS', 'DES']):
            # Distinguish Density vs Velocity based on column names
            is_density = any('dens' in c or 'number' in c for c in cols)
            if is_density:
                meta = {'label': 'N', 'unit': '[cm⁻³]', 'type': 'scalar'}
            else:
                meta = {'label': 'V', 'unit': '[km/s]', 'type': 'vector'}
                
        elif 'HPCA' in key_upper:
            # Usually density or flux, assuming density for dominant moments
            meta = {'label': 'N', 'unit': '[cm⁻³]', 'type': 'scalar'}
            
        elif any(x in key_upper for x in ['FEEPS', 'EIS']):
            meta = {'label': 'J', 'unit': '[flux]', 'type': 'scalar'}

        if kind in ('vector', 'scalar'):
            meta = {'label': df.attrs.get('label', key), 'unit': f"[{df.attrs.get('unit', '')}]", 'type': kind}
        coord = (df.attrs.get('coord') or ('' if kind == 'scalar' else info.get('coord', ''))).upper()

        title = _interval_title(probe, meta['label'], coord, df.index)

        # --- Subsampling with Persistence ---
        # Cache subsampled data to avoid recomputing on every rerun
        cache_key = f"{key}_{subsample_pts}_{len(df)}"
        subsample_cache = st.session_state.setdefault('subsample_cache', {})
        if cache_key not in subsample_cache:
            subsample_cache[cache_key] = _subsample_df(df, subsample_pts)
            while len(subsample_cache) > 8:  # bounded: old settings are not kept forever
                subsample_cache.pop(next(iter(subsample_cache)))
        plot_df = subsample_cache[cache_key]
        
        # --- Plotting ---
        # Simple help text (avoiding Streamlit components with Material Icons font issues)
        st.caption("Click a legend item to show or hide it · drag to zoom · double-click to reset · more tools top right")
        
        # Call the new unified plotter with metadata
        fig = plot_time_series(plot_df, meta, title=title)
        
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        
        # --- Caption with Metadata and Cadence ---
        if len(df) > 1:
            try:
                # Calculate average cadence
                time_diffs = (df.index[1:] - df.index[:-1]).total_seconds()
                avg_dt = np.median(time_diffs)
                fs = 1 / avg_dt if avg_dt > 0 else 0
                
                # Metadata string
                instr = info.get('instrument', key).upper()
                rate = info.get('data_rate', '').upper()
                lvl = info.get('level', '').lower()
                
                meta_str = f"MMS{probe} {instr} ({rate}/{lvl})" + (f" · {coord}" if coord else "")
                stats_str = f"{len(plot_df):,} displayed / {len(df):,} total points | fs ≈ {fs:.2f} Hz (dt ≈ {avg_dt:.4f} s)"
                
                st.caption(f"{meta_str} — {stats_str}")
            except Exception:
                st.caption(f"{key}: {len(plot_df):,} of {len(df):,} points")
        
        # Subsample hint
        st.caption("Plot resolution follows **Subsample points** in the sidebar")


def _plot_generic_vector(df, title: str, y_label: str, colors: dict):
    """Generic vector plot for E-field, position, etc."""
    import plotly.graph_objects as go
    
    fig = go.Figure()
    
    for col in df.columns:
        color = colors.get(col, '#1f77b4')
        fig.add_trace(go.Scattergl(
            x=df.index, y=df[col],
            mode='lines', name=col,
            line=dict(color=color, width=1)
        ))
    
    fig.update_layout(
        title=title,
        yaxis_title=y_label,
        template='plotly_white',
        hovermode='x unified',
        height=500,
        legend=dict(orientation='h', y=1.02, x=1, xanchor='right')
    )
    
    return fig


def _plot_generic_scalar(df, title: str, key: str):
    """Generic scalar plot for density, flux, current, etc."""
    import plotly.graph_objects as go
    from plots import SCALAR_COLOR, INSTRUMENT_UNITS
    
    fig = go.Figure()
    
    for col in df.columns:
        fig.add_trace(go.Scattergl(
            x=df.index, y=df[col],
            mode='lines', name=col,
            line=dict(color=SCALAR_COLOR, width=1.5)
        ))
    
    # Try to get units for y-axis
    units = INSTRUMENT_UNITS.get(key.lower(), '')
    y_label = f"{key} ({units})" if units else key
    
    fig.update_layout(
        title=title,
        yaxis_title=y_label,
        template='plotly_white',
        hovermode='x unified',
        height=450,
        legend=dict(orientation='h', y=1.02, x=1, xanchor='right')
    )
    
    return fig


def render_psd_analysis(datasets: dict, info: dict, subsample_pts: int):
    """Render Power Spectral Density analysis with smart fitting and dual fit support."""
    import pandas as pd
    from physics import find_target_alpha_range
    
    st.markdown("### Power spectral density")
    st.caption("Calculated using the Welch (1967) method.")
    
    # Filter to only include DataFrames
    valid_datasets = {k: v for k, v in datasets.items() 
                      if isinstance(v, pd.DataFrame) and not v.empty}
    
    if not valid_datasets:
        st.warning("No data for PSD analysis yet. Load a dataset first")
        return
    
    dataset_keys = list(valid_datasets.keys())
    
    # =========================================================================
    # STRUCTURE-DEFINING WIDGETS (Outside Form - Instant Rerun)
    # =========================================================================
    
    # Dataset Selection
    if len(dataset_keys) == 1:
        selected_key = dataset_keys[0]
        st.caption(f"**Dataset:** {selected_key}")
    else:
        selected_key = st.selectbox("Dataset", dataset_keys, key="psd_dataset")
    
    df = valid_datasets[selected_key]
    columns = list(df.columns)
    
    # Variable Selection
    selected_col = st.selectbox("Variable", columns, key="psd_col")
    
    # Compute PSD (cached) on full-resolution data. Subsampling is for display
    # only: decimating before Welch aliases power and moves the Nyquist frequency.
    df_psd = df

    data = df_psd[selected_col].values
    clean_data = data[~np.isnan(data)]
    time_data = df_psd.index.values.astype('datetime64[ns]')
    
    # Optional sampling frequency override for known MMS cadences
    instr = (info.get('instrument', '') or '').lower()
    rate = (info.get('data_rate', '') or '').lower()
    fs_override = None
    try:
        if instr == 'fgm' and rate == 'brst':
            fs_override = 128.0
    except Exception:
        fs_override = None

    try:
        with _timed("PSD compute", st.session_state.get("perf_telemetry", False)):
            psd = cached_psd(data, time_data, fs_override or 0.0)
    except Exception as e:
        st.error(f"PSD computation failed: {e}")
        return
    
    # Get frequency bounds
    f_pos = psd.frequencies[psd.frequencies > 0]
    if len(f_pos) == 0:
        st.error("No valid frequency data")
        return
        
    f_min_data, f_max_data = float(f_pos.min()), float(f_pos.max())
    
    units = _psd_unit(_unit_of(selected_key, df))
    
    # Default frequency ranges
    log_f_min = np.log10(f_min_data)
    log_f_max = np.log10(f_max_data)
    log_range = log_f_max - log_f_min
    default_fit1_fmin = float(10 ** (log_f_min + log_range * 0.15))
    default_fit1_fmax = float(10 ** (log_f_min + log_range * 0.45))
    default_fit2_fmin = float(10 ** (log_f_min + log_range * 0.55))
    default_fit2_fmax = float(10 ** (log_f_min + log_range * 0.85))
    
    # Fitting Mode (Outside Form - Instant Rerun)
    col_mode, col_dual = st.columns([2, 1])
    with col_mode:
        fit_mode = st.radio(
            "Fitting mode",
            ["Manual range", "Target spectral index"],
            horizontal=True,
            key="psd_fit_mode",
            help="Manual: Specify f_min/f_max. Target: Auto-find range matching α."
        )
    with col_dual:
        enable_dual_fit = st.checkbox(
            "Enable fit 2",
            value=False,
            key="psd_dual_fit",
            help="Add second spectral slope fit"
        )
    
    # =========================================================================
    # VALUE INPUTS (Inside Form - Waits for Submit)
    # =========================================================================
    with st.form(key="psd_control_form"):
        
        if fit_mode == "Manual range":
            # --- MANUAL MODE ---
            st.markdown("**Fit 1 (red)**")
            c1, c2 = st.columns(2)
            with c1:
                fit1_fmin_str = st.text_input(
                    "f₁ min [Hz]",
                    value=f"{default_fit1_fmin:.4f}",
                    key="psd_fit1_fmin_input"
                )
            with c2:
                fit1_fmax_str = st.text_input(
                    "f₁ max [Hz]",
                    value=f"{default_fit1_fmax:.4f}",
                    key="psd_fit1_fmax_input"
                )
            target_alpha1 = None
            target_alpha2 = None
            
            if enable_dual_fit:
                st.markdown("**Fit 2 (green)**")
                c3, c4 = st.columns(2)
                with c3:
                    fit2_fmin_str = st.text_input(
                        "f₂ min [Hz]",
                        value=f"{default_fit2_fmin:.4f}",
                        key="psd_fit2_fmin_input"
                    )
                with c4:
                    fit2_fmax_str = st.text_input(
                        "f₂ max [Hz]",
                        value=f"{default_fit2_fmax:.4f}",
                        key="psd_fit2_fmax_input"
                    )
            else:
                fit2_fmin_str, fit2_fmax_str = f"{default_fit2_fmin:.4f}", f"{default_fit2_fmax:.4f}"
                
        else:
            # --- TARGET SPECTRAL INDEX MODE ---
            fit1_fmin, fit1_fmax = default_fit1_fmin, default_fit1_fmax
            fit2_fmin, fit2_fmax = default_fit2_fmin, default_fit2_fmax
            
            if enable_dual_fit:
                c1, c2 = st.columns(2)
                with c1:
                    target_alpha1 = st.number_input(
                        "Target α₁ (Fit 1)", min_value=-5.0, max_value=0.0,
                        value=-5/3, step=0.1, format="%.2f",
                        key="psd_target_alpha1",
                        help="e.g., -1.67 for Kolmogorov"
                    )
                with c2:
                    target_alpha2 = st.number_input(
                        "Target α₂ (Fit 2)", min_value=-5.0, max_value=0.0,
                        value=-8/3, step=0.1, format="%.2f",
                        key="psd_target_alpha2",
                        help="e.g., -2.67 for Kinetic"
                    )
            else:
                target_alpha1 = st.number_input(
                    "Target α₁", min_value=-5.0, max_value=0.0,
                    value=-5/3, step=0.1, format="%.2f",
                    key="psd_target_alpha1_solo",
                    help="e.g., -1.67 for Kolmogorov, -2.67 for Kinetic"
                )
                target_alpha2 = None
        
        submitted = st.form_submit_button("Update plot", width="stretch", type="primary")

    def _parse_float_in_range(val_str: str, min_val: float, max_val: float, label: str):
        try:
            val = float(val_str)
        except Exception:
            st.error(f"{label} must be a number")
            return None
        if val < min_val or val > max_val:
            st.error(f"{label} must be between {min_val:.4f} and {max_val:.4f} Hz")
            return None
        return val
    
    # =========================================================================
    # PLOTTING (always render - auto-load on page open)
    # =========================================================================
    fit1_range = None
    fit2_range = None
    
    # Compute Fit 1 range
    if fit_mode == "Manual range":
        fit1_fmin = _parse_float_in_range(fit1_fmin_str, f_min_data, f_max_data, "f₁ min")
        fit1_fmax = _parse_float_in_range(fit1_fmax_str, f_min_data, f_max_data, "f₁ max")
        if fit1_fmin is not None and fit1_fmax is not None:
            if fit1_fmin >= fit1_fmax:
                st.error("f₁ min must be below f₁ max")
            else:
                fit1_range = (fit1_fmin, fit1_fmax)
    else:
        try:
            f1_min, f1_max, _ = find_target_alpha_range(psd.frequencies, psd.power, target_alpha1)
            fit1_range = (f1_min, f1_max)
        except Exception as e:
            st.error(f"Fit 1 range error: {e}")
    
    # Compute Fit 2 range (if enabled)
    if enable_dual_fit:
        if fit_mode == "Manual range":
            fit2_fmin = _parse_float_in_range(fit2_fmin_str, f_min_data, f_max_data, "f₂ min")
            fit2_fmax = _parse_float_in_range(fit2_fmax_str, f_min_data, f_max_data, "f₂ max")
            if fit2_fmin is not None and fit2_fmax is not None:
                if fit2_fmin >= fit2_fmax:
                    st.error("f₂ min must be below f₂ max")
                else:
                    fit2_range = (fit2_fmin, fit2_fmax)
        else:
            try:
                f2_min, f2_max, _ = find_target_alpha_range(psd.frequencies, psd.power, target_alpha2)
                fit2_range = (f2_min, f2_max)
            except Exception as e:
                st.error(f"Fit 2 range error: {e}")
    
    # Plot
    st.caption("Hover for exact values · click a legend item to show or hide it · drag to zoom · double-click to reset")
    
    try:
        # Construct dynamic title & metadata
        probe = info.get('probe', '?')
        instr = info.get('instrument', 'FGM').upper()
        coord = info.get('coord', 'GSM').upper()
        rate = info.get('data_rate', 'srvy')
        level = info.get('level', 'l2')
        dataset_str = f"MMS{probe} {instr} {coord} ({rate}/{level})"
        plot_title = f"{dataset_str} | {selected_col}"

        fig, alpha1, alpha2 = create_psd_plot(
            psd.frequencies, psd.power, title=plot_title,
            psd_units=units, fit1_range=fit1_range, fit2_range=fit2_range
        )
        st.plotly_chart(fig, width="content", config=PSD_CONFIG)
        
        # =================================================================
        # RESULTS - Clean, readable metrics
        # =================================================================
        if alpha1 is not None or alpha2 is not None:
            st.markdown("#### Spectral indices")
            
            col1, col2 = st.columns(2)
            
            targets = {}
            if fit_mode != "Manual range":
                targets = {1: target_alpha1, 2: target_alpha2 if enable_dual_fit else None}
            for col, n, alpha, rng, name in (
                (col1, 1, alpha1, fit1_range, "α₁ (inertial)"),
                (col2, 2, alpha2, fit2_range, "α₂ (kinetic)"),
            ):
                if alpha is None or not rng:
                    continue
                with col:
                    st.metric(label=name, value=f"{alpha:.3f}")
                    st.caption(f"`{rng[0]:.3f} – {rng[1]:.3f} Hz`")
                    target = targets.get(n)
                    if target is not None and abs(alpha - target) > 0.2:
                        st.caption(
                            f"No range in this spectrum has a slope near {target:.2f}; "
                            f"this is the closest match. A longer interval reaches lower frequencies."
                        )
        
        # Metadata Footer
        st.markdown(
            f"<div style='font-size: 0.8125rem; color: #85858b; margin-top: 12px; line-height: 1.6;'>"
            f"{dataset_str}<br>"
            f"<span class='mono'>fs {psd.sampling_frequency:.1f} Hz · window {psd.nperseg} · "
            f"N {len(clean_data):,} · Δf {psd.sampling_frequency / psd.nperseg:.3g} Hz</span>"
            "</div>",
            unsafe_allow_html=True
        )
        
    except Exception as e:
        st.error(f"Plotting error: {e}")


def render_pdf_analysis(datasets: dict, info: dict, subsample_pts: int):
    """Render PDF & Moments analysis."""
    import pandas as pd
    import plotly.graph_objects as go
    # Ensure physics functions are available
    from physics import compute_pdf_robust, cached_stats, compute_kde
    
    st.markdown("### PDF and moments")
    
    # Filter to only include DataFrames (not CDFLoader objects)
    valid_datasets = {k: v for k, v in datasets.items() 
                      if isinstance(v, pd.DataFrame) and not v.empty}
    
    if not valid_datasets:
        st.warning("No data for PDF analysis yet. Load a dataset first")
        return
    
    # 1. UI CLEANUP: Automatically use the active dataset (first one)
    dataset_keys = list(valid_datasets.keys())
    selected_key = dataset_keys[0]
    if len(dataset_keys) > 1:
        selected_key = st.selectbox("Dataset", dataset_keys, key="pdf_dataset")

    # Full-resolution data: the histogram and moments are cheap, and
    # decimating would bias the tails of the distribution.
    df = valid_datasets[selected_key]
    columns = list(df.columns)
    
    # Variable Selector (Top)
    c_sel, _ = st.columns([1, 2])
    with c_sel:
        selected_col = st.selectbox("Variable", columns, key="pdf_col")
    
    data = df[selected_col].values
    clean_data = data[np.isfinite(data)]
    
    # --- SPLIT LAYOUT ---
    c_left, c_right = st.columns([2, 1])
    
    # === LEFT: VISUALIZATION & CONTROLS ===
    with c_left:
        with st.container(border=True):
            st.markdown("##### Plot settings")
            
            # Controls Row 1
            c_bins, c_log = st.columns([2, 1])
            bins = c_bins.slider("Bins", 20, 200, 50, key="pdf_bins")
            logy = c_log.checkbox("Log Y", key="pdf_logy")

            # Controls Row 2 (Plot Type & Kernel)
            c_type, c_kernel = st.columns([1.5, 1])
            plot_type = c_type.radio("Plot type", ["Histogram", "KDE (PDF Line)", "Combined"], horizontal=True, key="pdf_type")
            
            kde_kernel = 'gaussian'
            if plot_type in ["KDE (PDF Line)", "Combined"]:
                kde_kernel = c_kernel.selectbox(
                    "Kernel", 
                    ['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'],
                    key="pdf_kernel"
                )
        
        # Plotting Logic
        try:
            fig = go.Figure()
            units = _unit_of(selected_key, df) or "a.u."
            
            # Histogram Calculation
            if plot_type in ["Histogram", "Combined"]:
                with _timed("PDF compute", st.session_state.get("perf_telemetry", False)):
                    pdf_res = compute_pdf_robust(clean_data, bins)
                bin_width = pdf_res.bin_centers[1] - pdf_res.bin_centers[0] if len(pdf_res.bin_centers) > 1 else 1.0
                
                fig.add_trace(go.Bar(
                    x=pdf_res.bin_centers, 
                    y=pdf_res.density,
                    name='Histogram',
                    marker_color='#1f77b4',
                    opacity=0.7 if plot_type == "Combined" else 1.0,
                    width=bin_width * 0.9
                ))
                
            # KDE Calculation
            if plot_type in ["KDE (PDF Line)", "Combined"]:
                with _timed("KDE compute", st.session_state.get("perf_telemetry", False)):
                    kde_x, kde_y = compute_kde(clean_data, kernel=kde_kernel, n_points=500)
                if len(kde_x) > 0:
                    fig.add_trace(go.Scatter(
                        x=kde_x, y=kde_y, mode='lines', name=f'KDE ({kde_kernel})',
                        line=dict(color='#d62728', width=2.5)
                    ))
    
            # Styles matches TS/PSD
            fig.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='black', family='Arial, sans-serif'),
                title=dict(text=""),
                xaxis_title=dict(text=f"{selected_col} [{units}]", font=dict(size=16, color='black')),
                yaxis_title=dict(text="Probability Density", font=dict(size=16, color='black')),
                height=550, # Slightly smaller to fit layout
                hovermode='x unified',
                showlegend=True,
                legend=dict(
                    orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
                    bgcolor='rgba(255,255,255,0.95)', bordercolor='rgba(0,0,0,0.3)', borderwidth=1,
                    font=dict(size=14, color='black')
                ),
                margin=dict(l=70, r=40, t=20, b=60),
            )
            
            grid_color = '#E5E5E5'
            fig.update_xaxes(showgrid=True, gridcolor=grid_color, gridwidth=1, tickfont=dict(size=13, color='black'), showline=True, linewidth=1, linecolor='black', mirror=True)
            fig.update_yaxes(showgrid=True, gridcolor=grid_color, gridwidth=1, tickfont=dict(size=13, color='black'), showline=True, linewidth=1, linecolor='black', mirror=True, zeroline=True)
            
            if logy:
                fig.update_yaxes(type="log")
                
            st.plotly_chart(fig, width="stretch", config={'editable': False, 'displayModeBar': True})
            
        except Exception as e:
            st.error(f"Plotting error: {e}")

    # === RIGHT: STATISTICAL SUMMARY ===
    with c_right:
        with st.container(border=True):
            st.markdown("#### Statistical summary")
            try:
                with _timed("Stats compute", st.session_state.get("perf_telemetry", False)):
                    stats = cached_stats(clean_data)
                
                st.markdown(_stats_table_html(stats, n_nan=int(np.sum(~np.isfinite(data)))),
                            unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Stats Error: {e}")


def render_summary_analysis(datasets: dict, info: dict, subsample_pts: int):
    """Render Summary Statistics analysis."""
    import pandas as pd
    st.markdown("### Summary statistics")
    
    # Filter to only include DataFrames (not CDFLoader objects)
    valid_datasets = {k: v for k, v in datasets.items() 
                      if isinstance(v, pd.DataFrame) and not v.empty}
    
    if not valid_datasets:
        st.warning("No data for the summary yet. Load a dataset first")
        return
    
    dataset_keys = list(valid_datasets.keys())
    selected_key = st.selectbox("Dataset", dataset_keys, key="sum_dataset")
    
    df = valid_datasets[selected_key]
    columns = list(df.columns)
    selected_col = st.selectbox("Variable", columns, key="sum_col")
    
    data = df[selected_col].values
    clean_data = data[~np.isnan(data)]
    time_data = df.index.values.astype('datetime64[ns]')
    

    # Quick time series preview
    plot_df = _subsample_df(df[[selected_col]], min(subsample_pts, 8000))
    meta = {'label': selected_col, 'unit': '', 'type': 'scalar'}
    fig = plot_time_series(plot_df, meta, title=f"{selected_key}: {selected_col}")

    st.plotly_chart(fig, width="stretch")
    
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("##### Statistics")
        try:
            with _timed("Stats compute", st.session_state.get("perf_telemetry", False)):
                stats = cached_stats(clean_data)
            st.markdown(_stats_table_html(stats, n_nan=int(np.sum(~np.isfinite(data)))), unsafe_allow_html=True)
        except Exception as e:
            st.error(str(e))
    
    with c2:
        st.markdown("##### Quick PSD")
        try:
            with _timed("PSD compute", st.session_state.get("perf_telemetry", False)):
                psd = cached_psd(data, time_data)
            units = _psd_unit(_unit_of(selected_key, df))
            fig, _, _ = create_psd_plot(psd.frequencies, psd.power, psd_units=units)
            fig.update_layout(height=350)
            st.plotly_chart(fig, width="stretch")
        except Exception as e:
            st.error(str(e))


def render_pvi_analysis(datasets: dict, info: dict, subsample_pts: int = 100_000):
    """
    Render Partial Variance of Increments (PVI) analysis.
    
    Detects intermittent coherent structures using vector increments.
    """
    import plotly.graph_objects as go
    from physics import compute_pvi
    from plots import PLOTLY_CONFIG, PUBLICATION_LAYOUT, COLORS, GRID_COLOR
    
    st.markdown("### Partial variance of increments (PVI)")
    
    # 1. Definition Section
    st.markdown(r"""
    The **Partial Variance of Increments (PVI)** is a method to identify coherent structures and quantify intermittency.
    
    $$PVI(t, \tau) = \frac{|\Delta \mathbf{B}(t, \tau)|}{\sqrt{\langle |\Delta \mathbf{B}(t, \tau)|^2 \rangle}}$$
    
    where $\Delta \mathbf{B}(t, \tau) = \mathbf{B}(t + \tau) - \mathbf{B}(t)$ is the vector increment of the magnetic field.
    Values of $PVI > \theta$ (typically 3) indicate non-Gaussian, intermittent events.
    """)
    
    # 2. Controls
    # Allow lags up to ~1 s at any cadence (8192 samples for burst SCM/EDP).
    max_lag = 100
    for _df in datasets.values():
        if isinstance(_df, pd.DataFrame) and len(_df) > 1:
            _dt = np.median(np.diff(_df.index.values[:10_000]).astype('int64')) / 1e9
            if _dt > 0:
                max_lag = max(max_lag, min(len(_df) // 10, int(round(1.0 / _dt))))
    with st.container():
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            lag = st.slider(
                "Lag τ (samples)", 
                min_value=1, 
                max_value=max_lag, 
                value=1,
                help="Separation between data points for increment calculation."
            )
        with c2:
            threshold = st.number_input(
                "Threshold θ",
                min_value=0.0,
                value=3.0,
                step=0.1,
                help="PVI level above which structures are identified (Greco et al. 2018)."
            )
        # Empty c3 for spacing
            
    st.markdown("---")
    
    # 3. Processing & Visualization per Dataset
    for key, df in datasets.items():
        # Clean data (ensure numeric)
        # Assuming df has Bx, By, Bz columns OR BL, BM, BN.
        cols = df.columns
        
        # 1. Try Standard XYZ
        bx = next((c for c in cols if c.upper() in ['BX', 'VX', 'EX', 'X']), None)
        by = next((c for c in cols if c.upper() in ['BY', 'VY', 'EY', 'Y']), None)
        bz = next((c for c in cols if c.upper() in ['BZ', 'VZ', 'EZ', 'Z']), None)
        
        # 2. Try LMN (L->x, M->y, N->z)
        bl = next((c for c in cols if c in ['BL', 'VL', 'B_L']), None)
        bm = next((c for c in cols if c in ['BM', 'VM', 'B_M']), None)
        bn = next((c for c in cols if c in ['BN', 'VN', 'B_N']), None)
        
        if bx and by and bz:
            vector_cols = [bx, by, bz]
        elif bl and bm and bn:
            vector_cols = [bl, bm, bn]
        else:
            st.warning(f"Dataset {key} has no 3 vector components (XYZ or LMN), skipped")
            continue
            
        data_vectors = df[vector_cols].values
        clean_mask = np.isfinite(data_vectors).all(axis=1)
        clean_vectors = data_vectors[clean_mask]
        clean_time = df.index[clean_mask]
        
        if len(clean_vectors) < lag + 10:
            st.error(f"Not enough data in {key} for lag {lag}.")
            continue
            
        # Compute PVI
        with _timed("PVI compute", st.session_state.get("perf_telemetry", False)):
            pvi, kurtosis, rms = compute_pvi(clean_vectors, lag=lag)
        
        # Align time
        pvi_time = clean_time[:-lag]
        
        # --- Visualization ---
        st.subheader(f"PVI series ({key})")
        # Standard Tip placed small right under title
        unit = _unit_of(key, df)
        dt_s = np.median(np.diff(clean_time.values).astype('int64')) / 1e9 if len(clean_time) > 1 else float('nan')
        st.caption(f"τ = `{lag * dt_s:.3g} s` · RMS increment `{rms:.3g} {unit}` · change τ to pick out structures at other scales")
        
        # Identify peaks
        peaks_mask = pvi > threshold
        n_peaks = np.sum(peaks_mask)
        max_pvi = np.max(pvi) if len(pvi) > 0 else 0
        
        # Plot: statistics above use every sample; the trace shows the min/max
        # envelope so burst SCM/EDP (millions of points) stays responsive.
        plot_pvi = _subsample_df(pd.DataFrame({'pvi': pvi}, index=pvi_time), subsample_pts)
        fig = go.Figure()
        
        # Main PVI line (Black)
        fig.add_trace(go.Scatter(
            x=plot_pvi.index,
            y=plot_pvi["pvi"].to_numpy(),
            mode='lines',
            name='PVI',
            line=dict(color='black', width=1.5),
            hovertemplate='PVI: %{y:.2f}<extra></extra>'
        ))
        
        # Threshold Line (Standard Red)
        fig.add_hline(
            y=threshold, 
            line_dash="dash", 
            line_color=COLORS[3], 
            annotation_text=f"θ = {threshold}",
            annotation_position="top right",
            annotation_font=dict(color=COLORS[3])
        )
            
        # Apply Publication Layout STRICTLY
        layout = PUBLICATION_LAYOUT.copy()
        layout.update(
            title=dict(
                text=f"Partial Variance of Increments (Lag τ={lag})",
                font=dict(size=20, color='black'),
                x=0.5,
                xanchor='center',
                y=0.95
            ),
            xaxis_title=dict(
                text="Epoch [UTC]",
                font=dict(size=16, color='black')
            ),
            yaxis_title=dict(
                text="PVI Index",
                font=dict(size=16, color='black')
            ),
            height=450,
            showlegend=True
        )
        fig.update_layout(layout)
        
        # Match Grid Styling exactly
        grid_style = dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            gridwidth=1,
            tickfont=dict(size=13, color='black'),
            showline=True,
            linewidth=1,
            linecolor='black',
            mirror=True
        )
        
        fig.update_xaxes(**grid_style)
        fig.update_xaxes(title_standoff=15)
        
        fig.update_yaxes(**grid_style)
        fig.update_yaxes(title_standoff=15, zeroline=True, zerolinecolor='rgba(0,0,0,0.3)')
        
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        
        # --- Statistics Panel ---
        st.markdown("#### Statistics")
        sc1, sc2, sc3 = st.columns(3)
        
        with sc1:
            st.metric("Maximum PVI", f"{max_pvi:.2f}")
        with sc2:
            st.metric("Samples above θ", f"{n_peaks:,}", help=f"Number of samples with PVI > {threshold}. Neighbouring samples of one structure are counted separately.")
        with sc3:
            st.metric("Increment kurtosis", f"{kurtosis:.2f}", help="Pearson kurtosis of |ΔB|. Values > 3 indicate intermittency.")


_FORM_KEYS = {"inst_key", "probe", "fpi_species", "start_date", "end_date", "start_time", "end_time", "start_mode"}
_FORM_PREFIXES = ("rate_", "dt_", "q_", "sp_", "c_")


def main():
    """Main application entry point."""
    
    # Apply dark theme CSS
    apply_custom_css()
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'download_info' not in st.session_state:
        st.session_state.download_info = {}
    if 'upload_info' not in st.session_state:
        st.session_state.upload_info = {}
    
    # Keep the form choices while the analysis view is shown: Streamlit drops
    # the state of widgets that are not drawn, and "Load new data" should
    # come back to the last request, not to the defaults.
    for k in list(st.session_state.keys()):
        if k in _FORM_KEYS or k.startswith(_FORM_PREFIXES):
            st.session_state[k] = st.session_state[k]

    # Render sidebar (always visible)
    analysis_mode, subsample_pts = render_sidebar()
    
    # Main content area
    if not st.session_state.get('data_loaded', False):
        # Show data loader wizard
        render_data_loader()
    else:
        # Show analysis view
        if analysis_mode:
            render_analysis(analysis_mode, subsample_pts)
        else:
            st.info("Select an analysis mode from the sidebar.")


if __name__ == "__main__":
    main()
