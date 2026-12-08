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
    page_title="MMS Turbulence Lab",
    page_icon="assets/favicon.png",
    layout="wide",
    initial_sidebar_state="expanded"
)




import io
import numpy as np

# Local imports
from styles import apply_custom_css
from utils import CDFLoader
from physics import compute_psd_welch, compute_statistics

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

def _break_gaps(sub, full):
    """Insert one NaN row just after every data gap (step > 3 cadences) so lines are not drawn across it."""
    import pandas as pd
    t = full.index.values.astype('datetime64[ns]').astype('int64')
    if len(t) < 3:
        return sub
    d = np.diff(t)
    dt = np.median(d[:20_000])
    gaps = np.nonzero(d > 3 * dt)[0]
    if not len(gaps) or len(gaps) > 5000:
        return sub
    nan_rows = pd.DataFrame(np.nan, columns=sub.columns,
                            index=pd.to_datetime(t[gaps] + d[gaps] // 2))
    return pd.concat([sub, nan_rows]).sort_index()


def _subsample_df(df, target_pts: int):
    return _break_gaps(_subsample_minmax(df, target_pts), df)


def _subsample_minmax(df, target_pts: int):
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


def _show(fig, key: str, methods: str = "", config=None):
    """Draw a figure with an export menu below it: PDF or SVG at a journal column width, plus
    a methods paragraph. Files are drawn only when a download button is pressed."""
    from plots import PLOTLY_CONFIG
    st.plotly_chart(fig, width="stretch", config=config or PLOTLY_CONFIG)
    with st.popover("Export Figure", width="content"):
        from export import WIDTHS_MM, default_height_mm, figure_bytes
        c1, c2, c3 = st.columns([2, 1, 1])
        col = c1.segmented_control("Width", list(WIDTHS_MM), default="Single column", key=f"exw_{key}") \
            or "Single column"
        w = WIDTHS_MM[col]
        h = c2.number_input("Height [mm]", 30, 240, int(default_height_mm(fig, w)), key=f"exh_{key}_{col}")
        pt = c3.selectbox("Font [pt]", [7, 8, 9, 10], index=1, key=f"exf_{key}")
        st.caption(f"{w:g} × {h} mm, {pt} pt sans-serif, no title (it belongs in the caption). "
                   "Lines and points are vectors; colour maps are embedded at 300 dpi.")
        d1, d2 = st.columns(2)
        d1.download_button("PDF", data=lambda: figure_bytes(fig, 'pdf', w, h, pt), file_name=f"{key}.pdf",
                           mime="application/pdf", on_click="ignore", key=f"expdf_{key}", width="stretch")
        d2.download_button("SVG", data=lambda: figure_bytes(fig, 'svg', w, h, pt), file_name=f"{key}.svg",
                           mime="image/svg+xml", on_click="ignore", key=f"exsvg_{key}", width="stretch")
        if methods:
            st.markdown("**Methods**")
            st.code(methods, language=None, wrap_lines=True)


def _period(df) -> str:
    """'between 13:05:30 and 13:08:00 UT on 16 October 2015' for a dataset's span."""
    a, b = df.index[0], df.index[-1]
    if a.date() == b.date():
        return f"between {a:%H:%M:%S} and {b:%H:%M:%S} UT on {a.day} {a:%B %Y}"
    return f"between {a:%d %B %Y %H:%M} and {b:%d %B %Y %H:%M} UT"


# ============================================================================
# Mission Info Dialog
# ============================================================================

@st.dialog("MMS Mission", width="large")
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
        <h4>Instruments in This App</h4>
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
        <h4>Science Objectives</h4>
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
        <h4>Selected MMS Results</h4>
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
    t1.date_input("Start Date", key="start_date", min_value=first_day, max_value=today,
                  format="YYYY-MM-DD", on_change=_sync_end_date)
    t2.time_input("Start Time (UTC)", key="start_time", step=60)
    t3.date_input("End Date", key="end_date", min_value=first_day, max_value=today, format="YYYY-MM-DD")
    t4.time_input("End Time (UTC)", key="end_time", step=60)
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


# Pages are created in main(); kept here so any page can switch to another
PAGES = {}


def _go(page: str):
    st.switch_page(PAGES[page], query_params=_share_params() or None)


# Shareable links: the request lives in the address, so a link (or a reload) reopens the same
# products, spacecraft, interval and page: ?sc=1&t0=...&t1=...&p=inst,rate,datatype,quantity,species,coord
_SPEC_FIELDS = ('inst', 'rate', 'datatype', 'quantity', 'species', 'coord')
_LINK_FMT = '%Y-%m-%dT%H:%M:%S'


def _share_params() -> dict:
    req = st.session_state.get('request')
    if not st.session_state.get('data_loaded') or not req or not req.get('specs'):
        return {}
    return {'sc': req['probe'], 't0': req['trange'][0].replace(' ', 'T'), 't1': req['trange'][1].replace(' ', 'T'),
            'p': [",".join(str(sp.get(f) or '') for f in _SPEC_FIELDS) for sp in req['specs']]}


def _request_from_link():
    """The request in the address, or None. Raises ValueError for a malformed link."""
    from datetime import datetime
    qp = st.query_params
    if not {'sc', 't0', 't1', 'p'} <= set(qp.keys()):
        return None
    probe = qp.get('sc')
    if probe not in ('1', '2', '3', '4', 'all'):
        raise ValueError(f"unknown spacecraft '{probe}'")
    t0, t1 = (datetime.strptime(qp.get(k), _LINK_FMT) for k in ('t0', 't1'))
    if not t0 < t1:
        raise ValueError("the interval ends before it starts")
    specs = []
    for item in qp.get_all('p'):
        parts = item.split(',')
        if len(parts) != len(_SPEC_FIELDS):
            raise ValueError(f"cannot read the product '{item}'")
        spec = dict(zip(_SPEC_FIELDS, parts))
        if spec['inst'] not in INSTRUMENTS or spec['rate'] not in INSTRUMENTS[spec['inst']].rates:
            raise ValueError(f"unknown product '{item}'")
        specs.append(spec)
    fmt = '%Y-%m-%d %H:%M:%S'
    return {'specs': specs, 'probe': probe, 'trange': [t0.strftime(fmt), t1.strftime(fmt)]}


def _open_link():
    """Load the request in the address once per session, when nothing is loaded yet."""
    if st.session_state.get('data_loaded') or st.session_state.get('link_tried'):
        return
    st.session_state['link_tried'] = True
    try:
        req = _request_from_link()
    except ValueError as e:
        st.session_state['link_error'] = f"The link could not be read: {e}"
        return
    if not req:
        return
    with st.spinner("Loading the linked interval"):
        _restore_request(req)
    if st.session_state.get('request') != req:
        st.session_state['link_error'] = ("Could not load the linked interval: "
                                          + (st.session_state.pop('sidebar_error', '') or 'no data'))


def _sync_link():
    """Keep the address in step with the loaded request, so it can be copied and shared."""
    want = _share_params()
    if not want:
        return
    have = {k: (st.query_params.get_all(k) if k == 'p' else st.query_params.get(k)) for k in st.query_params.keys()}
    if have != want:
        st.query_params.from_dict(want)


def _share_link() -> str:
    from urllib.parse import urlencode
    base = (st.context.url or '').split('?')[0]
    return f"{base}?{urlencode(_share_params(), doseq=True)}"


APP_LEDE = (
    "Load field and particle data from NASA's Magnetospheric Multiscale (MMS) mission on one or all four "
    "spacecraft and study them in one place: event overviews, the upstream solar wind and the region of "
    "the interval, plasma parameters, power and wavelet "
    "spectra with spectral ranges classified by plasma scale, PDFs, turbulence intensity, structure functions, "
    "scale-dependent kurtosis, the energy cascade rate and PVI. "
    "Data come straight from the MMS Science Data Center."
)

# Published events with burst data, as starting points
EXAMPLE_EVENTS = [
    ("Dayside magnetopause electron diffusion region (Burch et al. 2016)", "2015-10-16 13:05:30", "2015-10-16 13:08:00"),
    ("Magnetotail electron diffusion region (Torbert et al. 2018)", "2017-07-11 22:33:30", "2017-07-11 22:34:30"),
]


def _use_example():
    from datetime import datetime
    choice = st.session_state.get("example_event")
    for name, t0, t1 in EXAMPLE_EVENTS:
        if name == choice:
            a, b = datetime.strptime(t0, "%Y-%m-%d %H:%M:%S"), datetime.strptime(t1, "%Y-%m-%d %H:%M:%S")
            st.session_state["start_date"], st.session_state["start_time"] = a.date(), a.time()
            st.session_state["end_date"], st.session_state["end_time"] = b.date(), b.time()
            inst_key = st.session_state.get("inst_key", "fgm")
            if 'brst' in INSTRUMENTS[inst_key].rates:
                st.session_state[f"rate_{inst_key}"] = 'brst'
    st.session_state["example_event"] = None


def _request_summary(req: dict) -> tuple:
    """(products, spacecraft, time) strings for a load request."""
    specs = req.get('specs', [])
    products = " + ".join(_spec_label(s) for s in specs) or "Uploaded file"
    probe = req.get('probe', '')
    sc = "MMS1–4" if probe == "all" else f"MMS{probe}"
    t0, t1 = req.get('trange', ['', ''])
    when = f"{t0[:16]} – {t1[11:16] if t0[:10] == t1[:10] else t1[:16]}"
    return products, sc, when


def render_data_loader():
    """Main page: what the app does, then the data form."""
    st.markdown("## MMS Turbulence Lab")
    st.markdown(f"<p class='lede'>{APP_LEDE}</p>", unsafe_allow_html=True)

    req = st.session_state.get('request')
    if st.session_state.get('data_loaded') and req:
        products, sc, when = _request_summary(req)
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown(f"<div class='loaded-banner'><span>Loaded</span> {products}, {sc}, {when}</div>",
                    unsafe_allow_html=True)
        if c2.button("Back to Analysis", width="stretch"):
            _go('ts')

    mode = st.segmented_control(
        "Start With", ["Load MMS Data", "Plot Orbits", "Upload CDF File"],
        default="Load MMS Data", key="start_mode", label_visibility="collapsed",
    ) or "Load MMS Data"

    if mode == "Load MMS Data":
        render_nasa_download_form()
    elif mode == "Plot Orbits":
        render_orbit_form()
    else:
        render_upload_form()

    st.markdown(
        """
        <div class="ack">
            This work relies on the efforts of the whole MMS team, including instrument development,
            science operations and the Science Data Center at the University of Colorado.
            <a href="https://doi.org/10.1007/s11214-015-0164-9" target="_blank">Burch et al. 2016, Space Sci. Rev.</a>
            <p class="author">Built by <a href="https://dwojcik1.github.io" target="_blank">Dariusz A. Wójcik</a></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _spec_label(spec: dict) -> str:
    inst = INSTRUMENTS[spec['inst']]
    parts = [inst.short, RATE_LABELS.get(spec['rate'], spec['rate'].upper())]
    if spec['inst'] == 'fpi':
        parts.append({'': 'DIS + DES', 'dis-moms': 'DIS', 'des-moms': 'DES'}.get(spec['datatype'], spec['datatype']))
    elif spec['datatype'] and len(inst.rates.get(spec['rate'], [])) > 1:
        parts.append(spec['datatype'].upper())
    if spec['quantity'] and len(quantities_for(inst, spec['datatype'] or 'dis-moms')) > 1:
        parts.append(spec['quantity'])
    if spec['species'] and len(inst.species.get(spec['datatype'], [])) > 1:
        parts.append(SPECIES_LABELS.get(spec['species'], spec['species']))
    if spec['coord'] and len(coords_for(inst, spec['quantity'])) > 1:
        parts.append(spec['coord'].upper())
    return ", ".join(parts)


def _add_spec(spec: dict):
    extras = st.session_state.setdefault("extra_products", [])
    if spec not in extras:
        extras.append(dict(spec))


def _remove_spec(i: int):
    extras = st.session_state.get("extra_products", [])
    if 0 <= i < len(extras):
        extras.pop(i)


def _spec_sdc(spec: dict, probe: str) -> list:
    """SDC file specs behind one form selection on one spacecraft (nothing is downloaded)."""
    inst = INSTRUMENTS[spec['inst']]
    if spec['inst'] == 'fgm':
        return [dict(probe=probe, instrument='fgm', rate=spec['rate'], level=inst.level, descriptor=None)]
    return [pr.sdc for pr in resolve(spec['inst'], probe, spec['rate'], spec['datatype'], spec['quantity'],
                                     spec['species'], spec['coord'] or 'gse')]


def _load_spec(spec: dict, probe: str, trange: list):
    """Load one form selection on one spacecraft: ({key: DataFrame}, [SDC file specs])."""
    from downloader import load_mms_universal, load_products
    inst = INSTRUMENTS[spec['inst']]
    coord = spec['coord'] or 'gse'
    if spec['inst'] == 'fgm':
        datasets = load_mms_universal(instrument='fgm', trange=trange, probe=probe,
                                      data_rate=spec['rate'], level=inst.level, coord=coord)
        for df in datasets.values():
            df.attrs.update(kind='vector', label='B', unit='nT', coord=coord.upper())
    else:
        products = resolve(spec['inst'], probe, spec['rate'], spec['datatype'], spec['quantity'],
                           spec['species'], coord)
        datasets = load_products(products, trange)
    for df in datasets.values():
        df.attrs.update(probe=probe, rate=spec['rate'], instrument=inst.short, level=inst.level)
    return datasets, _spec_sdc(spec, probe)


def _run_load(specs: list, probe_choice: str, trange: list) -> list:
    """Load every product on every chosen spacecraft into the session. Returns the errors."""
    probes = ["1", "2", "3", "4"] if probe_choice == "all" else [probe_choice]
    datasets, sdc, errors = {}, [], []
    with _timed("Download", st.session_state.get("perf_telemetry", False)):
        for sp in specs:
            for p in probes:
                try:
                    loaded, sdc_specs = _load_spec(sp, p, trange)
                except Exception as e:
                    errors.append(f"{_spec_label(sp)}{f' MMS{p}' if len(probes) > 1 else ''}: {e}")
                    continue
                sdc.extend(sdc_specs)
                for k, df in loaded.items():
                    key = k
                    if len(specs) > 1 and df.attrs.get('kind') != 'spectrogram':
                        key = f"{k} {df.attrs.get('label', '')}".strip()
                    if len(probes) > 1:
                        key = f"{key} (MMS{p})"
                    while key in datasets:
                        key += "'"
                    datasets[key] = df
    if not datasets:
        return errors or ["no data"]
    main_spec = specs[-1]
    inst = INSTRUMENTS[main_spec['inst']]
    first = next(iter(datasets.values()))
    shorts = list(dict.fromkeys(d.attrs.get('instrument', '') for d in datasets.values()))
    st.session_state.data = datasets
    st.session_state.data_loaded = True
    st.session_state.subsample_cache = {}
    st.session_state.load_warnings = errors
    st.session_state.download_info = {
        'probe': probe_choice, 'probes': probes,
        'data_rate': main_spec['rate'] if len(specs) == 1 else '',
        'level': inst.level if len(specs) == 1 else '',
        'coord': first.attrs.get('coord') or (main_spec['coord'] or '').upper(),
        'datatype': main_spec['datatype'], 'quantity': main_spec['quantity'], 'species': main_spec['species'],
        'trange': trange, 'instrument': ", ".join(s_ for s_ in shorts if s_), 'specs': specs, 'sdc': sdc,
        'source': ", ".join(sorted({v.attrs.get('source') for v in datasets.values() if v.attrs.get('source')})),
    }
    req = {'specs': [dict(s) for s in specs], 'probe': probe_choice, 'trange': list(trange)}
    st.session_state.request = req
    hist = [h for h in st.session_state.get('history', []) if h != req]
    st.session_state.history = ([req] + hist)[:8]
    return errors


def _shift_request(direction: int):
    """Load the same products for the previous (-1) or next (+1) window of the same length."""
    from datetime import datetime
    req = st.session_state.get('request')
    if not req:
        return
    fmt = '%Y-%m-%d %H:%M:%S'
    t0, t1 = (datetime.strptime(t, fmt) for t in req['trange'])
    d = (t1 - t0) * direction
    new = [(t0 + d).strftime(fmt), (t1 + d).strftime(fmt)]
    errors = _run_load(req['specs'], req['probe'], new)
    if st.session_state.get('request', {}).get('trange') != new:
        st.session_state['sidebar_error'] = "; ".join(errors)
    else:
        _set_form_time(new)


def _set_form_time(trange):
    from datetime import datetime
    fmt = '%Y-%m-%d %H:%M:%S'
    a, b = (datetime.strptime(t, fmt) for t in trange)
    st.session_state["start_date"], st.session_state["start_time"] = a.date(), a.time()
    st.session_state["end_date"], st.session_state["end_time"] = b.date(), b.time()


def _restore_request(req: dict):
    """Put a past request back into the form and load it."""
    specs = req['specs']
    st.session_state["extra_products"] = [dict(s) for s in specs[:-1]]
    last = specs[-1]
    st.session_state["inst_key"] = last['inst']
    st.session_state["probe"] = req['probe']
    st.session_state[f"rate_{last['inst']}"] = last['rate']
    _set_form_time(req['trange'])
    errors = _run_load(specs, req['probe'], req['trange'])
    if st.session_state.get('request') != req:
        st.session_state['sidebar_error'] = "; ".join(errors)


@st.cache_data(show_spinner=False, ttl=120)
def _estimate(specs_json: str, probe_choice: str, start: str, end: str):
    import json
    from datetime import datetime
    from downloader import download_estimate
    probes = ["1", "2", "3", "4"] if probe_choice == "all" else [probe_choice]
    sdc = [s for sp in json.loads(specs_json) for p in probes for s in _spec_sdc(sp, p)]
    try:
        return download_estimate(sdc, datetime.fromisoformat(start), datetime.fromisoformat(end))
    except Exception:
        return None


def _fmt_bytes(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


def _fmt_eta(s: float) -> str:
    """Expected time as a range: downloads from the SDC vary by about ±30 % from hour to hour."""
    lo, hi = 0.8 * s, 1.4 * s
    if hi < 20:
        return "under 20 s"
    a, b = _fmt_seconds(lo), _fmt_seconds(hi)
    if a == b:
        return f"about {a}"
    if a.split()[-1] == b.split()[-1]:
        a = a.rsplit(" ", 1)[0]
    return f"{a} to {b}"


def _fmt_seconds(s: float) -> str:
    if s < 60:
        return f"{max(5, int(round(s / 5) * 5))} s"
    if s < 3600:
        return f"{int(round(s / 60))} min"
    return f"{s / 3600:.1f} h"


@st.cache_data(show_spinner=False, ttl=1800)
def _day_events(day: str):
    """SDC events touching this UTC day (burst segments, survey regions, mode changes)."""
    from datetime import datetime, timedelta
    from downloader import sdc_events
    d0 = datetime.strptime(day, "%Y-%m-%d")
    try:
        ev = sdc_events(d0 - timedelta(days=1), d0 + timedelta(days=1))
    except Exception:
        return None
    return ev[(ev['end'] >= d0) & (ev['start'] < d0 + timedelta(days=1))].reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=1800)
def _day_files(probe, instrument, rate, level, descriptor, day):
    from downloader import sdc_day_files
    try:
        return sdc_day_files(probe, instrument, rate, level, descriptor, day)
    except Exception:
        return None


def _pick_burst_interval():
    """Table row picked: put that burst interval into the time range and switch to burst."""
    from datetime import timedelta
    sel = st.session_state.get("burst_table")
    rows = sel.selection.rows if sel else []
    table = st.session_state.get("_burst_rows")
    if not rows or table is None:
        return
    row = table.iloc[rows[0]]
    t0 = row['start'].to_pydatetime().replace(second=0, microsecond=0)
    t1 = row['end'].to_pydatetime()
    if t1.second or t1.microsecond:
        t1 = t1.replace(second=0, microsecond=0) + timedelta(minutes=1)
    st.session_state["start_date"], st.session_state["start_time"] = t0.date(), t0.time()
    st.session_state["end_date"], st.session_state["end_time"] = t1.date(), t1.time()
    inst_key = st.session_state.get("inst_key")
    if inst_key in INSTRUMENTS and 'brst' in INSTRUMENTS[inst_key].rates:
        st.session_state[f"rate_{inst_key}"] = 'brst'


_RATE_COLORS = {'brst': '#2ca02c', 'fast': '#1f77b4', 'srvy': '#1f77b4', 'slow': '#9a9a9a'}


def _render_availability(start, end, probe: str, inst_key: str, rate: str, datatype: str):
    """What exists on the start date for this instrument: its files at every data rate,
    the burst intervals with their SITL comments, and the survey modes."""
    import pandas as pd
    import plotly.graph_objects as go
    from downloader import burst_intervals
    from plots import PLOTLY_CONFIG
    inst = INSTRUMENTS[inst_key]
    day = start.strftime("%Y-%m-%d")
    day0 = pd.Timestamp(day)
    day1 = day0 + pd.Timedelta(days=1)
    with st.expander(f"{inst.short} Data Availability on {day}", expanded=(rate == 'brst')):
        ev = _day_events(day)
        bursts = burst_intervals(ev) if ev is not None and not ev.empty else pd.DataFrame(
            columns=['start', 'end', 'segments', 'comment'])
        sc = f"mms{probe}"
        lanes = []
        for r in inst.rates:
            dts = inst.rates[r]
            d = datatype if datatype in dts else dts[0]
            files = _day_files(probe, inst.sdc_id or inst.key, r, inst.level, d, day)
            if not files:
                continue
            starts = pd.to_datetime([f[0] for f in files])
            nxt = list(starts[1:]) + [day1]
            ends = []
            for s0, s1 in zip(starts, nxt):
                if r == 'brst':
                    cover = bursts[(bursts['start'] <= s0 + pd.Timedelta(seconds=30)) & (bursts['end'] > s0)]
                    e = cover['end'].max() if len(cover) else s0 + pd.Timedelta(minutes=2)
                    ends.append(min(e, s1))
                else:
                    ends.append(min(s1, day1))
            label = f"{inst.short} {RATE_LABELS.get(r, r.upper())}" + (f" {d.upper()}" if len(dts) > 1 and inst_key != 'fpi' else "")
            lanes.append((label, pd.DataFrame({
                'start': starts, 'end': ends,
                'description': [f"file {_fmt_bytes(f[1])}" for f in files]}), _RATE_COLORS.get(r, '#1f77b4')))
        if ev is not None and 'brst' in inst.rates and not bursts.empty:
            lanes.append(("Burst (SITL)", bursts.rename(columns={'comment': 'description'}), '#2ca02c'))
        if ev is not None and inst_key != 'mec':
            lanes.append(("Fast survey", ev[(ev['type'] == 'SROI') & (ev['sc'] == sc)], '#1f77b4'))
        if ev is not None and inst_key == 'fpi':
            lanes.append(("FPI slow", ev[(ev['type'] == 'mode_change') & (ev['sc'] == sc)], '#9a9a9a'))
        lanes = [l for l in lanes if not l[1].empty]
        if not lanes:
            st.caption(f"No {inst.short} files or events found for MMS{probe} on this day.")
            return
        fig = go.Figure()
        for name, rows, color in lanes:
            s0 = rows['start'].clip(lower=day0)
            s1 = rows['end'].clip(upper=day1)
            dur_ms = (s1 - s0).dt.total_seconds().clip(lower=20) * 1000
            fig.add_trace(go.Bar(
                y=[name] * len(rows), x=dur_ms, base=s0, orientation='h', marker_color=color,
                name=name, showlegend=False, width=0.6,
                customdata=list(zip(rows['start'].dt.strftime('%H:%M:%S'), rows['end'].dt.strftime('%H:%M:%S'),
                                    rows['description'].fillna(''))),
                hovertemplate="%{customdata[0]} – %{customdata[1]}<br>%{customdata[2]}<extra>" + name + "</extra>",
            ))
        fig.add_vrect(x0=start, x1=end, fillcolor='rgba(70,100,220,0.12)', line_width=0)
        fig.update_layout(
            height=60 + 34 * len(lanes), margin=dict(l=150, r=20, t=10, b=30), barmode='overlay',
            plot_bgcolor='white', paper_bgcolor='white', font=dict(family='Space Grotesk, sans-serif'),
            xaxis=dict(type='date', range=[day0, day1], showline=True, linecolor='black', mirror=True,
                       tickfont=dict(color='black'), showgrid=True, gridcolor='#E5E5E5'),
            yaxis=dict(categoryorder='array', categoryarray=[l[0] for l in lanes][::-1],
                       showline=True, linecolor='black', mirror=True, tickfont=dict(color='black')),
        )
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        st.caption(f"Shaded: the chosen window. File bars are MMS{probe} {inst.short} files (hover for size); "
                   "burst intervals are taken on all four spacecraft at once.")
        if 'brst' not in inst.rates:
            return
        if bursts.empty:
            st.caption("No burst data were selected on this day.")
            return
        table = pd.DataFrame({
            'Start': bursts['start'].dt.strftime('%H:%M:%S'),
            'End': bursts['end'].dt.strftime('%H:%M:%S'),
            'Length': [_duration_text(a, b) for a, b in zip(bursts['start'], bursts['end'])],
            'Segments': bursts['segments'],
            'Scientist-in-the-Loop Comment': bursts['comment'],
        })
        st.session_state["_burst_rows"] = bursts
        st.dataframe(table, hide_index=True, width="stretch", key="burst_table",
                     on_select=_pick_burst_interval, selection_mode="single-row",
                     height=min(36 * (len(table) + 1) + 4, 320))
        st.caption("Pick a row to load that interval in burst mode")


def render_nasa_download_form():
    """Three steps: instrument, product, time range. Options come from catalog.py."""
    import json
    # --- 1. Instrument -------------------------------------------------------
    _step(1, "Instrument and Spacecraft")
    c_inst, c_probe = st.columns([3, 1])
    with c_inst:
        inst_key = st.selectbox(
            "Instrument", list(INSTRUMENTS), key="inst_key",
            format_func=lambda k: INSTRUMENTS[k].name,
        )
    inst = INSTRUMENTS[inst_key]
    with c_probe:
        probe = st.selectbox("Spacecraft", ["1", "2", "3", "4", "all"], key="probe",
                             format_func=lambda p: "All Four" if p == "all" else f"MMS{p}",
                             help="The four spacecraft fly in a tetrahedron, typically 10 to 160 km apart. "
                                  "All Four loads the same product on each, for overlays and formation shape.")
    probes = ["1", "2", "3", "4"] if probe == "all" else [probe]
    ref_probe = probes[0]
    st.caption(inst.desc)

    # --- 2. Product ----------------------------------------------------------
    _step(2, "Data Product")
    rates = list(inst.rates)
    n_slots = (1 + (inst_key == 'fpi' or any(len(v) > 1 for v in inst.rates.values()))
               + any(len(q) > 1 for q in inst.quantities.values())
               + any(len(v) > 1 for v in inst.species.values())
               + any(len(c) > 1 for c in inst.coords.values()))
    cols = st.columns(max(n_slots, 3))
    with cols[0]:
        rate = st.selectbox("Data Rate", rates, key=f"rate_{inst_key}",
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
    file_stem = "_".join(p for p in (f"mms{'*' if probe == 'all' else probe}", sdc_id, rate, level,
                                     descriptor or "") if p)
    latest = _latest_public_date(ref_probe, sdc_id, rate, level, descriptor)
    st.caption(
        f"Files `{file_stem}`, level {level.upper()} (the public science level)"
        + (f", newest public file {latest}" if latest else "")
    )

    spec = dict(inst=inst_key, rate=rate, datatype=datatype or '', quantity=quantity,
                species=species, coord=coord)
    extras = st.session_state.setdefault("extra_products", [])
    if extras:
        st.markdown("<div class='form-note' style='text-align:left'>Load List</div>", unsafe_allow_html=True)
        for i, s_ in enumerate(extras):
            c_lbl, c_rm = st.columns([5, 1], vertical_alignment="center")
            c_lbl.markdown(f"<div class='load-item'>{_spec_label(s_)}</div>", unsafe_allow_html=True)
            c_rm.button("Remove", key=f"rm_extra_{i}", on_click=_remove_spec, args=(i,), type="tertiary")
    in_list = spec in extras
    st.button("Already in the Load List" if in_list else "Add to the Load List",
              on_click=_add_spec, args=(spec,), disabled=in_list,
              help="Load several products for one interval. They are drawn as stacked panels on a shared time axis.")

    # --- 3. Time range -------------------------------------------------------
    _step(3, "Time Range")
    st.selectbox("Known Events", [e[0] for e in EXAMPLE_EVENTS], index=None, key="example_event",
                 placeholder="Start from a published event (optional)", on_change=_use_example,
                 label_visibility="collapsed")
    start, end = _time_range_inputs(latest)
    specs = extras + ([spec] if spec not in extras else [])
    notes = []
    duration = _duration_text(start, end)
    if end <= start:
        st.error("The end must be after the start")
    else:
        notes.append(f"Duration {duration}")
        if latest and start.strftime("%Y-%m-%d") > latest:
            notes.append(f"no public {inst.short} {rate.upper()} data after {latest} yet")
        else:
            tags = _files_in_window(ref_probe, sdc_id, rate, level, descriptor, start, end)
            if tags is not None:
                if not tags:
                    notes.append("no files cover this window")
                elif rate == 'brst':
                    times = ", ".join(t[11:16] for t in tags[:6]) + (" …" if len(tags) > 6 else "")
                    notes.append(f"{len(tags)} burst segment{'s' if len(tags) != 1 else ''} in this window, starting {times}")
        est = _estimate(json.dumps(specs, sort_keys=True), probe, start.isoformat(), end.isoformat())
        long_load = None
        if est and est['files']:
            size = f"{est['files']} file{'s' if est['files'] != 1 else ''}, {_fmt_bytes(est['total'])}"
            if est['missing'] == 0:
                notes.append(f"{size}, all in the local cache")
            elif est['seconds'] > 40:
                long_load = (f"Long first load: {size}, of which {_fmt_bytes(est['missing'])} must be downloaded. "
                             f"Expect {_fmt_eta(est['seconds'])}. Repeat loads read the local cache "
                             "and take seconds. A shorter window, survey rate or one spacecraft is faster.")
            else:
                notes.append(f"{size} to download, {_fmt_eta(est['seconds'])}")
        st.caption(", ".join(notes))
        if long_load:
            st.warning(long_load)
    _render_availability(start, end, ref_probe, inst_key, rate, datatype or 'dis-moms')

    n_loads = len(specs) * len(probes)
    if len(specs) > 1:
        button_label = f"Load {len(specs)} Products" + (" on All Four Spacecraft" if probe == "all" else "")
    else:
        button_label = f"Load {inst.short} Data" + (" on All Four Spacecraft" if probe == "all" else "")
    if st.button(button_label, type="primary", width="stretch", disabled=end <= start):
        trange = [start.strftime('%Y-%m-%d %H:%M:%S'), end.strftime('%Y-%m-%d %H:%M:%S')]
        with st.spinner(f"Downloading {n_loads} dataset{'s' if n_loads != 1 else ''}"):
            errors = _run_load(specs, probe, trange)
        if st.session_state.get('request', {}).get('trange') == trange and st.session_state.get('data_loaded') \
                and st.session_state.get('request', {}).get('specs') == specs:
            _go('ts')
        else:
            st.error("Download failed. " + "; ".join(errors))
            if rate == 'brst':
                st.caption("Burst data exist only for selected intervals. The burst intervals for this "
                           "day are listed under the time range.")
    st.markdown("<div class='form-note'>Data stay in this session until you export them</div>",
                unsafe_allow_html=True)


def render_orbit_form():
    """Orbit projections of the four spacecraft from MEC ephemeris."""
    _step(1, "Projection")
    c1, c2 = st.columns(2)
    plane = c1.selectbox("Projection Plane", ['XY', 'XZ', 'YZ'], index=0)
    coord_sys = c2.selectbox("Coordinates", ['GSE', 'GSM', 'SM', 'GEO'], index=0)
    probes = st.multiselect("Spacecraft", [1, 2, 3, 4], default=[1, 2, 3, 4],
                            format_func=lambda p: f"MMS{p}")
    _step(2, "Time Range")
    latest = _latest_public_date('1', 'mec', 'srvy', 'l2', 'epht89q')
    start, end = _time_range_inputs(latest)
    if latest:
        st.caption(f"Ephemeris (MEC) available to {latest}")
    if st.button("Plot Orbits", type="primary", width="stretch", disabled=end <= start):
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
    """Upload a CDF file: its vector and scalar variables become datasets."""
    import pandas as pd
    _step(1, "Upload a CDF File")
    uploaded_file = st.file_uploader("CDF File", type=['cdf'], label_visibility="collapsed",
                                     help="A CDF file from MMS or another space physics mission.")
    if uploaded_file is None:
        return
    try:
        loader = CDFLoader.from_uploaded_file(uploaded_file)
        time_data = loader.get_time_data()
        if time_data is None:
            st.error("No time variable found in the CDF file.")
            return
        datasets = {}
        for name in loader.get_plottable_variables() if hasattr(loader, 'get_plottable_variables') else []:
            try:
                arr = np.asarray(loader.get_variable_data(name))
                if arr.ndim == 1 and len(arr) == len(time_data):
                    datasets[name] = pd.DataFrame({name: arr}, index=pd.to_datetime(time_data))
                elif arr.ndim == 2 and len(arr) == len(time_data) and arr.shape[1] in (3, 4):
                    cols = ['X', 'Y', 'Z', 'T'][:arr.shape[1]]
                    datasets[name] = pd.DataFrame(arr, columns=cols, index=pd.to_datetime(time_data))
            except Exception:
                continue
        if not datasets:
            datasets = {'CDF': loader}
        st.session_state.data = datasets
        st.session_state.data_loaded = True
        st.session_state.download_info = {}
        st.session_state.request = {'specs': [], 'probe': '', 'trange': ['', ''], 'file': uploaded_file.name}
        st.session_state.upload_info = {'filename': uploaded_file.name}
        _go('ts')
    except Exception as e:
        st.error(f"Error loading file: {e}")


# ============================================================================
# Sidebar: the command centre
# ============================================================================

_RESOLUTIONS = [2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 0]


def _sb_label(text: str, first: bool = False):
    st.markdown(f"<div class='sb-label{' first' if first else ''}'>{text}</div>", unsafe_allow_html=True)


def _render_export(data: dict):
    dataset_keys = [k for k, v in data.items() if hasattr(v, 'to_csv')]
    if not dataset_keys:
        st.caption("Nothing to export")
        return
    export_dataset = (dataset_keys[0] if len(dataset_keys) == 1
                      else st.selectbox("Dataset", dataset_keys, key="export_dataset"))
    export_format = st.selectbox("Format", ["CSV (.csv)", "Text (.txt)", "CDF (.cdf)"], key="export_format")
    df = data.get(export_dataset)
    big = len(df) > 1_000_000
    gz = ".gz" if big else ""
    stem = "".join(ch if ch.isalnum() else "_" for ch in export_dataset.lower()).strip("_")

    def _export_text(sep):
        header = [str(col).replace('_', '') for col in df.columns]
        if big:
            buf = io.BytesIO()
            df.to_csv(buf, sep=sep, index=True, header=header,
                      compression={'method': 'gzip', 'compresslevel': 1})
            return buf.getvalue()
        return df.to_csv(sep=sep, index=True, header=header)

    if big and "CDF" not in export_format:
        st.caption(f"{len(df):,} rows: exported gzip-compressed")
    if "CSV" in export_format:
        st.download_button("Download CSV", data=lambda: _export_text(','), file_name=f"mms_{stem}.csv{gz}",
                           mime="application/gzip" if big else "text/csv", width="stretch")
    elif "Text" in export_format:
        st.download_button("Download TXT", data=lambda: _export_text('\t'), file_name=f"mms_{stem}.txt{gz}",
                           mime="application/gzip" if big else "text/plain", width="stretch")
    else:
        dl_info = dict(st.session_state.get("download_info", {}))
        if not dl_info.get('sdc'):
            st.caption("Original CDF files exist only for data loaded from the SDC")
            return
        export_key = repr(sorted((k, str(v)) for k, v in dl_info.items()))
        prepared = st.session_state.get("cdf_export")
        if not prepared or prepared.get("key") != export_key:
            if st.button("Prepare CDF", width="stretch"):
                try:
                    from downloader import export_sdc_files
                    with st.spinner("Collecting the CDF files"):
                        cdf_path, cdf_name = export_sdc_files(dl_info.get('sdc', []), dl_info['trange'])
                    with open(cdf_path, "rb") as f:
                        st.session_state["cdf_export"] = {"key": export_key, "name": cdf_name, "bytes": f.read()}
                    st.rerun()
                except Exception as e:
                    st.error(f"CDF export failed: {e}")
        else:
            st.download_button(f"Download {prepared['name']}", data=prepared["bytes"], file_name=prepared["name"],
                               mime="application/octet-stream", width="stretch")


def render_sidebar() -> int:
    """Loaded data and interval stepping, display resolution, export, mission info."""
    import pandas as pd
    with st.sidebar:
        # Logo at the top of the sidebar (placed by CSS in the header row); opens the home page
        # without a reload, so the loaded data stay
        if st.button("MMS Turbulence Laboratory, home", key="sb_logo"):
            _go('load')
        data = st.session_state.get('data') or {}
        loaded = st.session_state.get('data_loaded', False) and data
        req = st.session_state.get('request')

        if loaded and req:
            _sb_label("Loaded Data", first=True)
            if req.get('file'):
                st.markdown(f"<div class='sb-card'><b>{req['file']}</b></div>", unsafe_allow_html=True)
            else:
                products, sc, when = _request_summary(req)
                st.markdown(f"<div class='sb-card'><b>{products}</b><br>{sc}, "
                            f"{_duration_text(*[pd.Timestamp(t) for t in req['trange']])}"
                            f"<br><span class='mono'>{when}</span>"
                            + (f"<br>{reg}" if (reg := region_label(st.session_state.get('download_info', {})))
                               else "") + "</div>", unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                if c1.button("← Earlier", width="stretch", help="Same products, the window just before this one"):
                    with st.spinner("Loading"):
                        _shift_request(-1)
                    st.rerun()
                if c2.button("Later →", width="stretch", help="Same products, the window just after this one"):
                    with st.spinner("Loading"):
                        _shift_request(+1)
                    st.rerun()
            err = st.session_state.pop('sidebar_error', None)
            if err:
                st.caption(f"Could not load that window: {err}")
            c1, c2 = st.columns(2)
            if c1.button("New Request", width="stretch", help="Back to the data form, filled in with this request"):
                _go('load')
            history = [h for h in st.session_state.get('history', [])[1:] if h.get('specs')]
            with c2.popover("Recent", width="stretch", disabled=not history):
                for i, h in enumerate(history):
                    products, sc, when = _request_summary(h)
                    if st.button(f"{products}, {sc}, {when}", key=f"hist_{i}", type="tertiary"):
                        with st.spinner("Loading"):
                            _restore_request(h)
                        st.rerun()

            _sb_label("Display")
            largest = max((len(v) for v in data.values() if isinstance(v, pd.DataFrame)), default=0)
            if st.session_state.get("plot_res") not in _RESOLUTIONS:
                st.session_state["plot_res"] = 50_000
            res = st.select_slider(
                "Plot Resolution", _RESOLUTIONS, key="plot_res",
                format_func=lambda v: "Full" if v == 0 else f"{v // 1000}k",
                help="Points drawn per time-series plot. Each time bin keeps its minimum and maximum, "
                     "so spikes stay visible. Analysis always uses every sample.")
            pts = res or 10 ** 12
            if largest:
                shown = min(pts, largest)
                st.caption(f"{shown:,} of {largest:,} samples drawn ({100 * shown / largest:.0f}%)")
        else:
            pts = 50_000

        _sb_label("Tools", first=not loaded)
        c1, c2 = st.columns(2)
        if loaded:
            with c1.popover("Export", width="stretch"):
                _render_export(data)
            if _share_params():
                with c2.popover("Share Link", width="stretch"):
                    st.caption("This link reopens the same products, spacecraft, interval and page. "
                               "The address bar holds it too.")
                    st.code(_share_link(), language=None, wrap_lines=True)
            c1, c2 = st.columns(2)
        if c1.button("Mission Info", width="stretch", help="About the MMS mission"):
            view_mission_modal()
        st.checkbox("Show Timing", key="perf_telemetry",
                    help="Show how long downloads and computations take")
        st.markdown(
            "<div class='sidebar-author'>Built by "
            "<a href='https://dwojcik1.github.io' target='_blank'>Dariusz A. Wójcik</a></div>",
            unsafe_allow_html=True,
        )
    st.session_state["subsample_pts"] = pts
    return pts


# ============================================================================
# Analysis pages
# ============================================================================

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
    probe = _probe_of(df, info)
    unit = df.attrs.get('unit', '')
    title = _interval_title(probe, key, '', df.index)
    fig = plot_spectrogram(df, title=title, unit=unit,
                           energy_unit=df.attrs.get('energy_unit', 'keV'),
                           label=df.attrs.get('label', 'Flux'))
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    dt = np.median(np.diff(df.index.values[:10_000]).astype('int64')) / 1e9 if len(df) > 1 else float('nan')
    note = ""
    if key.startswith(('FEEPS', 'EIS')):
        note = (", omnidirectional: median over the working telescopes, robust to a bad eye" +
                ("; highest (integral) channel removed; no flat-field correction" if key.startswith('FEEPS') else ""))
    elif key.startswith('HPCA'):
        note = ", mean over the 16 polar anodes"
    st.caption(f"{len(df):,} spectra × {df.shape[1]} energy channels, cadence ≈ {dt:.3g} s, "
               f"colour is log₁₀ {df.attrs.get('label', 'flux')} [{unit}]{note}")
    st.caption("The PSD page treats each energy channel as a variable")


def _psd_unit(unit: str) -> str:
    """Unit of a power spectral density: nT → nT²/Hz, km/s → (km/s)²/Hz, cm⁻³ → (cm⁻³)²/Hz."""
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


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


def _probe_of(df, info) -> str:
    return str(getattr(df, 'attrs', {}).get('probe') or info.get('probe', '?'))


def _subsampled(key, df, subsample_pts):
    """Display copy of a dataset, cached per (dataset, point budget)."""
    cache_key = f"{key}_{subsample_pts}_{len(df)}"
    cache = st.session_state.setdefault('subsample_cache', {})
    if cache_key not in cache:
        cache[cache_key] = _subsample_df(df, subsample_pts)
        while len(cache) > 16:  # bounded: old settings are not kept forever
            cache.pop(next(iter(cache)))
    return cache[cache_key]


def _line_panel(key, df, subsample_pts):
    from plots import COMPONENT_COLORS
    plot_df = _subsampled(key, df, subsample_pts)
    cols = list(plot_df.columns)
    scalar = df.attrs.get('kind') == 'scalar'
    traces = []
    for i, c in enumerate(cols):
        if scalar:
            color = ["#000000", "#d62728", "#1f77b4", "#2ca02c"][i % 4]
        elif str(c).lower() in ('bt', 'vt', 'et', 'r'):
            color = '#000000'
        else:
            color = COMPONENT_COLORS[i % 3]
        name = f"|{df.attrs.get('label', '')}|" if str(c).lower() in ('bt', 'vt', 'et') else str(c)
        traces.append((name, plot_df.index, plot_df[c].to_numpy(), color))
    coord, unit = df.attrs.get('coord', ''), df.attrs.get('unit', '')
    return {'kind': 'lines', 'traces': traces,
            'ytitle': f"{key}{f' {coord}' if coord else ''}" + (f"<br>[{unit}]" if unit else "")}


def _spectrogram_panel(key, df, ytitle=None):
    return {'kind': 'spectrogram', 'df': df, 'unit': df.attrs.get('unit', ''),
            'energy_unit': df.attrs.get('energy_unit', 'keV'), 'label': df.attrs.get('label', 'Flux'),
            'ytitle': ytitle or f"{key}<br>E [{df.attrs.get('energy_unit', 'keV')}]"}


def _stack_title(datasets: dict, info: dict) -> str:
    first = next(iter(datasets.values()))
    probes = info.get('probes') or [info.get('probe', '?')]
    return _interval_title("1–4" if len(probes) > 1 else probes[0], '', '', first.index)


def _render_stacked(datasets: dict, info: dict, subsample_pts: int):
    from plots import plot_stack, PLOTLY_CONFIG
    budget = max(2000, subsample_pts // max(1, len(datasets)))
    panels = [(_spectrogram_panel(k, df) if df.attrs.get('kind') == 'spectrogram'
               else _line_panel(k, df, budget)) for k, df in datasets.items()]
    fig = plot_stack(panels, title=_stack_title(datasets, info))
    _show(fig, "time_series_stack", "Data: " + "; ".join(_data_sentence(k, df, info) for k, df in datasets.items()) + ".")
    st.caption("All panels share the time axis: zoom one and the others follow. "
               "Click a legend item to show or hide it; double-click to reset")


def _render_probe_overlay(datasets: dict, info: dict, subsample_pts: int):
    """Same product on the four spacecraft, one panel per component, MMS1-4 in their usual colours."""
    from plots import plot_stack, PLOTLY_CONFIG, PROBE_COLORS
    groups = {}
    for k, df in datasets.items():
        base = k.split(' (MMS')[0]
        groups.setdefault(base, []).append((_probe_of(df, info), k, df))
    budget = max(2000, subsample_pts // max(1, len(datasets)))
    panels = []
    for base, members in groups.items():
        first = members[0][2]
        if first.attrs.get('kind') == 'spectrogram':
            panels += [_spectrogram_panel(k, df, f"MMS{p} {base}<br>E [{df.attrs.get('energy_unit', 'keV')}]")
                       for p, k, df in members]
            continue
        unit, coord = first.attrs.get('unit', ''), first.attrs.get('coord', '')
        for col in first.columns:
            traces = []
            for p, k, df in members:
                if col in df.columns:
                    plot_df = _subsampled(k, df, budget)
                    traces.append((f"MMS{p}", plot_df.index, plot_df[col].to_numpy(), PROBE_COLORS.get(p, '#555')))
            col_name = f"|{first.attrs.get('label', '')}|" if str(col).lower() in ('bt', 'vt', 'et') else col
            panels.append({'kind': 'lines', 'traces': traces,
                           'ytitle': f"{base.split()[0]} {col_name}{f' {coord}' if coord else ''}"
                                     + (f"<br>[{unit}]" if unit else "")})
    fig = plot_stack(panels, title=_stack_title(datasets, info))
    _show(fig, "four_spacecraft", "Data: " + "; ".join(_data_sentence(k, df, info) for k, df in datasets.items()) + ".")
    st.caption("MMS1 black, MMS2 red, MMS3 green, MMS4 blue. Panels share the time axis; "
               "click a spacecraft in the legend to hide it on every panel")
    _render_formation(info)


@st.cache_data(show_spinner=False, ttl=3600)
def _formation(trange: tuple):
    """MEC positions of the four spacecraft and the tetrahedron shape over the interval."""
    import pandas as pd
    from datetime import datetime, timedelta
    from downloader import load_products
    from physics import tetrahedron_geometry
    fmt = '%Y-%m-%d %H:%M:%S'
    t0 = datetime.strptime(trange[0], fmt) - timedelta(minutes=1)
    t1 = datetime.strptime(trange[1], fmt) + timedelta(minutes=1)
    wide = [t0.strftime(fmt), t1.strftime(fmt)]  # MEC is 30 s, so pad short burst windows
    pos = {}
    for p in "1234":
        df = load_products(resolve('mec', p, 'srvy', 'epht89q', 'Position', '', 'gse'), wide)['MEC']
        pos[p] = df[['X', 'Y', 'Z']]
    idx = pos['1'].index
    arr = np.stack([pos[p].reindex(idx, method='nearest', tolerance=pd.Timedelta(seconds=45)).to_numpy()
                    for p in "1234"], axis=1)
    ok = np.all(np.isfinite(arr), axis=(1, 2))
    arr, idx = arr[ok], idx[ok]
    if not len(idx):
        raise ValueError("no common MEC times")
    geo = pd.DataFrame(tetrahedron_geometry(arr), index=idx)
    centre = arr.mean(axis=(0, 1)) / 6371.2
    return geo, centre


def _render_formation(info: dict):
    trange = info.get('trange')
    if not trange:
        return
    st.markdown("#### Formation")
    try:
        with st.spinner("Loading MEC ephemeris for the four spacecraft"):
            geo, centre = _formation(tuple(trange))
    except Exception as e:
        st.caption(f"Formation shape not available for this interval ({e})")
        return
    med = geo.median()
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(_table_html([
        ("Mean separation", f"{med['mean_sep']:.1f} km"),
        ("Shortest, longest pair", f"{geo['min_sep'].min():.0f}, {geo['max_sep'].max():.0f} km"),
        ("Quality factor Q", f"{med['q_rr']:.2f}"),
        ("Elongation E, planarity P", f"{med['elongation']:.2f}, {med['planarity']:.2f}"),
        ("Formation centre GSE", f"{centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f} R<sub>E</sub>")]),
        unsafe_allow_html=True)
    c2.caption("Medians over the interval from MEC positions (30 s). Q = (V / V_regular)^(1/3) compares the "
               "tetrahedron volume with a regular one of the same mean edge: 1 is regular, and below about 0.6 "
               "curlometer and gradient estimates degrade. E = 1 − b/a and P = 1 − c/b come from the "
               "volumetric tensor with semi-axes a ≥ b ≥ c (Robert et al. 1998); both are 0 for a regular "
               "tetrahedron.")



def _dataset_line(key, df, info) -> str:
    """One-line description of a dataset: spacecraft, instrument, rate, level, cadence, samples."""
    probe = _probe_of(df, info)
    instr = (df.attrs.get('instrument') or info.get('instrument') or str(key).split()[0]).upper()
    rate = (df.attrs.get('rate') or info.get('data_rate') or '').lower()
    level = (df.attrs.get('level') or info.get('level') or 'l2').upper()
    rate_txt = {'brst': 'burst', 'srvy': 'survey', 'fast': 'fast survey', 'slow': 'slow survey'}.get(rate, rate)
    dt = np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9 if len(df) > 1 else float('nan')
    fs = 1 / dt if dt > 0 else float('nan')
    cadence = f"{fs:.4g} samples/s" if fs >= 1 else f"one sample every {dt:.3g} s"
    return f"MMS{probe} {instr} {rate_txt}, level {level}, {cadence}, {len(df):,} samples"


def _data_sentence(key, df, info) -> str:
    """'MMS1 FGM burst, level L2, 128 samples/s, 19,201 samples (GSE), between ... UT on ...' for methods text."""
    coord = (df.attrs.get('coord') or '').upper() if df.attrs.get('kind') == 'vector' else ''
    return f"{_dataset_line(key, df, info)}{f' ({coord})' if coord else ''}, {_period(df)}"


def _valid(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def _lines(datasets: dict) -> dict:
    """Datasets that are time series (not energy spectrograms)."""
    return {k: v for k, v in _valid(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def _components(df) -> list:
    """Vector component columns, without the magnitude."""
    return [c for c in df.columns if str(c).lower() not in ('bt', 'vt', 'et', 'r', 'n', 'vsc', 't_par', 't_perp', 't')
            and df.attrs.get('kind') == 'vector'][:3]


def render_time_series_analysis(datasets: dict, info: dict, subsample_pts: int):
    from plots import plot_time_series, PLOTLY_CONFIG, auto_legend
    st.markdown("### Time Series")
    for warning in st.session_state.get('load_warnings') or []:
        st.warning(f"Not loaded: {warning}")

    valid = _valid(datasets)
    if not valid:
        st.info("The loaded file has no time series this app can draw.")
        return
    if len(valid) > 1:
        options = (["Four-Probe Overlay"] if len(info.get('probes') or []) > 1 else []) + \
                  ["Stacked Panels", "One Plot per Dataset"]
        if st.session_state.get("ts_layout") not in options:
            st.session_state["ts_layout"] = options[0]
        layout = st.segmented_control("Layout", options, key="ts_layout",
                                      label_visibility="collapsed") or options[0]
        if layout == "Four-Probe Overlay":
            _render_probe_overlay(valid, info, subsample_pts)
            return
        if layout == "Stacked Panels":
            _render_stacked(valid, info, subsample_pts)
            return

    for key, df in valid.items():
        probe = _probe_of(df, info)
        kind = df.attrs.get('kind')
        if kind == 'spectrogram':
            _render_spectrogram(key, df, info)
            continue
        if kind not in ('vector', 'scalar'):
            kind = 'vector' if len(_components(df)) == 3 or df.shape[1] >= 3 else 'scalar'
        unit = df.attrs.get('unit', '')
        meta = {'label': df.attrs.get('label', key), 'unit': f"[{unit}]" if unit else '', 'type': kind}
        coord = (df.attrs.get('coord') or '').upper() if kind == 'vector' else ''
        title = _interval_title(probe, meta['label'], coord, df.index)
        plot_df = _subsampled(key, df, subsample_pts)
        fig = plot_time_series(plot_df, meta, title=title)
        fig = auto_legend(fig, width=1100)
        _show(fig, f"time_series_{''.join(ch for ch in key if ch.isalnum())}",
              f"Data: {_data_sentence(key, df, info)}.")
        st.caption(f"{_dataset_line(key, df, info)}" + (f", {coord}" if coord else "")
                   + f", {len(plot_df):,} points drawn (Plot Resolution in the sidebar)")


# ============================================================================
# Plasma parameters
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600)
def _plasma_inputs(probe: str, trange: tuple):
    """Interval medians of |B| (FGM survey) and FPI moments (fast, else burst)."""
    from downloader import load_mms_universal, load_products
    fgm = load_mms_universal(instrument='fgm', trange=list(trange), probe=probe, data_rate='srvy',
                             level='l2', coord='gse')['FGM']
    b = float(np.nanmedian(fgm['Bt']))
    errors = []
    for rate in ('fast', 'brst'):
        try:
            n = load_products(resolve('fpi', probe, rate, '', 'Number density'), list(trange))
            t = load_products(resolve('fpi', probe, rate, '', 'Temperature'), list(trange))
            v = load_products(resolve('fpi', probe, rate, 'dis-moms', 'Bulk velocity', '', 'gse'), list(trange))
            if not {'DIS', 'DES'} <= set(n) or not {'DIS', 'DES'} <= set(t):
                raise ValueError("ion or electron moments missing")
        except Exception as e:
            errors.append(f"{rate}: {e}")
            continue
        temp = {s_: float(np.nanmedian((t[s_]['T_par'] + 2 * t[s_]['T_perp']) / 3)) for s_ in ('DIS', 'DES')}
        return dict(b=b, n_i=float(np.nanmedian(n['DIS']['N'])), n_e=float(np.nanmedian(n['DES']['N'])),
                    t_i=temp['DIS'], t_e=temp['DES'], v=float(np.nanmedian(v['DIS']['Vt'])),
                    v_vec=np.nanmean(v['DIS'][['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), axis=0),
                    b_vec=np.nanmean(fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float), axis=0),
                    source=f"FGM survey and FPI {'fast survey' if rate == 'fast' else 'burst'} moments")
    raise ValueError("no FPI moments for this interval (" + "; ".join(errors) + ")")


_SCALE_MARKS = [('Ion gyrofrequency f_ci', 'f<sub>ci</sub>'), ('Taylor frequency of ρ_i', 'ρ<sub>i</sub>'),
                ('Taylor frequency of d_i', 'd<sub>i</sub>'), ('Lower hybrid frequency f_LH', 'f<sub>LH</sub>'),
                ('Taylor frequency of d_e', 'd<sub>e</sub>'), ('Taylor frequency of ρ_e', 'ρ<sub>e</sub>')]


def _plasma_probe(info) -> str:
    probes = info.get('probes') or [info.get('probe')]
    return str(probes[0]) if probes and str(probes[0]) in "1234" else ''


def _plasma_params(info, compute: bool = False):
    """Plasma parameters of the loaded interval if already computed (or compute=True). None otherwise."""
    from physics import plasma_parameters
    probe, trange = _plasma_probe(info), info.get('trange')
    if not probe or not trange or not trange[0]:
        return None
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('plasma_params', {})
    if key not in store and compute:
        store[key] = _plasma_inputs(probe, tuple(trange))
    if key not in store:
        return None
    inp = store[key]
    return inp, plasma_parameters(inp['b'], inp['n_i'], inp['n_e'], inp['t_i'], inp['t_e'], inp['v'])


def _compute_plasma_button(info, key: str, label: str = "Compute Plasma Parameters") -> bool:
    if st.button(label, key=key):
        try:
            with st.spinner("Loading FGM and FPI moments"):
                _plasma_params(info, compute=True)
            st.rerun()
        except Exception as e:
            st.error(str(e))
    return False


def render_plasma_page(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    st.markdown("### Plasma Parameters")
    probe = _plasma_probe(info)
    if not probe:
        st.info("Plasma parameters need MMS data loaded from the SDC (not an uploaded file).")
        return
    res = _plasma_params(info)
    if res is None:
        st.caption(f"Uses |B| from FGM and ion and electron moments from FPI on MMS{probe}, as medians over "
                   "the loaded interval. FPI fast survey moments are used, burst moments when fast survey "
                   "is missing. They are downloaded if not loaded already.")
        _compute_plasma_button(info, "pp_compute")
        return
    inp, params = res
    names = list(params)
    groups = [("Plasma", names[:10]), ("Frequencies", names[10:15]), ("Lengths", names[15:19]),
              ("Taylor-Shifted Frequencies", names[19:])]

    def _table(title, chunk):
        st.markdown(f"**{title}**")
        st.dataframe(pd.DataFrame({'Parameter': chunk,
                                   'Value': [f"{params[n][0]:.4g}" for n in chunk],
                                   'Unit': [params[n][1] for n in chunk]}),
                     hide_index=True, width="stretch", height=35 * (len(chunk) + 1) + 3)
    c1, c2 = st.columns(2)
    with c1:
        _table(*groups[0])
        _table(*groups[2])
    with c2:
        _table(*groups[1])
        _table(*groups[3])
    st.caption(f"MMS{probe}, {inp['source']}, medians over the interval. Proton-electron plasma. "
               "T = (T∥ + 2T⊥)/3, v_th = √(2kT/m), ρ = v_th/Ω_c, d = c/ω_p. The Taylor-shifted frequency "
               "f = |V_i| / 2πL puts a length L on the spacecraft-frame frequency axis; it holds when "
               "|V_i| ≫ V_A and fails in slow flows. Mark these frequencies on the PSD and wavelet pages.")

    mach = params['Alfvén Mach number V/V_A'][0]
    if mach < 2:
        st.warning(f"The flow is slow compared with the Alfvén speed (V/V_A = {mach:.2g}). Taylor's hypothesis "
                   "is unreliable here: read the Taylor-shifted frequencies as rough guides only.")
    with st.expander("Spacecraft Separation in Plasma Scales"):
        try:
            with st.spinner("Loading MEC ephemeris for the four spacecraft"):
                geo, _ = _formation(tuple(info['trange']))
            sep = float(geo['mean_sep'].median())
            lengths = {'d_e': params['Electron inertial length d_e'][0], 'ρ_e': params['Electron gyroradius ρ_e'][0],
                       'd_i': params['Ion inertial length d_i'][0], 'ρ_i': params['Ion gyroradius ρ_i'][0]}
            c1, c2 = st.columns(2, gap="large")
            c1.dataframe(pd.DataFrame({'Parameter': [f"Separation / {name}" for name in lengths],
                                       'Value': [f"{sep / length:.3g}" for length in lengths.values()],
                                       'Scale': [f"{name} = {length:.3g} km" for name, length in lengths.items()]}),
                         hide_index=True, width="stretch", height=35 * (len(lengths) + 1) + 3)
            c2.caption(f"Mean separation {sep:.1f} km. Below 1 the tetrahedron resolves that scale; "
                       "gradient and curlometer estimates need separations smaller than the structure.")
        except Exception as e:
            st.caption(f"Separation not available ({e})")


# ============================================================================
# Power spectral density
# ============================================================================

def _fs_override(df, info) -> float:
    instr = (df.attrs.get('instrument') or info.get('instrument', '') or '').lower()
    rate = (df.attrs.get('rate') or info.get('data_rate', '') or '').lower()
    return 128.0 if instr == 'fgm' and rate == 'brst' else 0.0


def _psd_of(df, col, fs):
    """Welch PSD of one column, or of the trace (sum over vector components)."""
    t = df.index.values.astype('datetime64[ns]')
    cols = _components(df) if col == "Trace" else [col]
    total = None
    for c in cols:
        r = cached_psd(df[c].values, t, fs)
        total = r if total is None else type(r)(total.frequencies, total.power + r.power,
                                               total.sampling_frequency, total.nperseg)
    return total


_MAGNITUDE_NAMES = {'bt': '|B|', 'et': '|E|', 'vt': '|V|'}


def _col_name(col) -> str:
    """Display name of a column: magnitudes as |B|, |E|, |V| rather than Bt, Et, Vt."""
    return _MAGNITUDE_NAMES.get(str(col).lower(), str(col))


def _var_label(df, col) -> str:
    label = df.attrs.get('label', '')
    if col == "Trace":
        return f"trace of {label or 'the vector'}"
    return _col_name(col)


def _parse_freqs(text: str):
    out = []
    for part in text.replace(';', ',').split(','):
        part = part.strip()
        if part:
            out.append(float(part))
    return sorted(out)


# ============================================================================
# Solar wind and region
# ============================================================================

ORBIT_PAD_H = 16  # hours of orbit shown either side of the interval


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _context_inputs(probe: str, trange: tuple):
    """OMNI around the interval and MEC positions (GSE, GSM) of one spacecraft."""
    from datetime import datetime, timedelta
    from downloader import load_omni, load_products
    fmt = '%Y-%m-%d %H:%M:%S'
    t0, t1 = datetime.strptime(trange[0], fmt), datetime.strptime(trange[1], fmt)
    pad = max(timedelta(hours=2), (t1 - t0))
    omni = load_omni(t0 - pad, t1 + pad)
    wide = [(t0 - timedelta(hours=ORBIT_PAD_H)).strftime(fmt), (t1 + timedelta(hours=ORBIT_PAD_H)).strftime(fmt)]
    pos = {}
    for c in ('gse', 'gsm'):
        df = load_products(resolve('mec', probe, 'srvy', 'epht89q', 'Position', '', c), wide)['MEC']
        pos[c] = df[['X', 'Y', 'Z']] / 6371.2
    return omni, pos['gse'], pos['gsm']


def _upstream_at(omni, index):
    """OMNI interpolated to the given times; short gaps (up to 10 min) are bridged."""
    if omni.empty:
        return omni.reindex(index)
    o = omni.interpolate(method='time', limit=10, limit_area='inside')
    return o.reindex(o.index.union(index)).interpolate(method='time', limit_area='inside').reindex(index)


_REGION_COLORS = {'Solar wind': '#e6a100', 'Magnetosheath': '#2e8b57', 'Magnetosphere': '#3566d6',
                  'Unknown': '#888888'}


def _region_result(probe, trange):
    """Region of the interval from the model boundaries, cached per session."""
    import pandas as pd
    from physics import classify_region
    omni, gse, gsm = _context_inputs(probe, tuple(trange))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    sel = (gse.index >= t0 - pd.Timedelta(seconds=45)) & (gse.index <= t1 + pd.Timedelta(seconds=45))
    g, m = gse[sel], gsm.reindex(gse.index[sel], method='nearest', tolerance=pd.Timedelta(seconds=20))
    up = _upstream_at(omni, g.index)
    if g.empty:
        raise ValueError("no MEC positions in this interval")
    nominal = bool(up[['Pdyn', 'Bz_GSM']].isna().all().any())
    if nominal:
        # No OMNI yet: average solar wind (Pdyn 2 nPa, Bz 0) and the unscaled Fairfield shock
        up['Pdyn'], up['Bz_GSM'], up['BSN_x'] = 2.0, 0.0, np.nan
    # Fill a missing upstream value with the interval median, so every position is classified
    for c in ('Pdyn', 'Bz_GSM', 'BSN_x'):
        up[c] = up[c].fillna(up[c].median())
    nose = np.hypot(np.hypot(up['BSN_x'], up['BSN_y'].fillna(0)), up['BSN_z'].fillna(0)).to_numpy()
    if nominal or not np.isfinite(nose).any():
        from physics import FAIRFIELD_BS_NOSE
        nose = np.full(len(up), FAIRFIELD_BS_NOSE)
    res = classify_region(g.to_numpy(), m.to_numpy(), up['Pdyn'].to_numpy(), up['Bz_GSM'].to_numpy(), nose)
    return dict(omni=omni, gse=gse, gsm=gsm, times=g.index, up=up, nose=nose, nominal=nominal, **res)


def region_label(info) -> str:
    """Short region label of the loaded interval if already computed this session, else ''."""
    probe, trange = _plasma_probe(info), tuple(info.get('trange') or ())
    cache = st.session_state.get('region_cache', {})
    res = cache.get((probe, trange)) or next((v for (p, t), v in cache.items() if t == trange), None)
    if not res:
        return ''
    reg = pd_mode(res['region'])
    near = pd_mode(res['near'])
    return reg + (f", near the {near}" if near else '')


def pd_mode(values) -> str:
    vals, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return str(vals[np.argmax(counts)]) if len(vals) else ''


def render_context_page(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plots import lab_style, auto_legend, PLOTLY_CONFIG
    from physics import shue_magnetopause, fairfield_bow_shock
    st.markdown("### Solar Wind and Region")
    probes = [str(p) for p in (info.get('probes') or [info.get('probe')]) if str(p) in "1234"]
    trange = info.get('trange')
    if not probes or not trange or not trange[0]:
        st.info("The solar wind and region need MMS data loaded from the SDC (not an uploaded file).")
        return
    probe = st.selectbox("Spacecraft", probes, format_func=lambda p: f"MMS{p}", key="ctx_probe") \
        if len(probes) > 1 else probes[0]
    cache = st.session_state.setdefault('region_cache', {})
    key = (probe, tuple(trange))
    if key not in cache:
        try:
            with st.spinner("Loading OMNI solar wind and MEC positions"):
                cache[key] = _region_result(probe, trange)
        except Exception as e:
            st.error(f"Could not determine the region: {e}")
            return
        st.rerun()  # the sidebar was drawn before this page: redraw it with the region
    res = cache[key]
    up, times = res['up'], res['times']
    if res.get('nominal'):
        st.warning("OMNI has no solar wind data for this interval yet (it is published one to two months "
                   "behind). The region uses average conditions, P_dyn 2 nPa and B_z 0, so treat it as a rough "
                   "guide; the model field is not computed.")

    # --- Region ---------------------------------------------------------------
    regions, counts = np.unique(res['region'].astype(str), return_counts=True)
    main_reg = str(regions[np.argmax(counts)])
    near = pd_mode(res['near'])
    pos = res['gse'].reindex(times).to_numpy()
    r_med = float(np.nanmedian(res['r']))
    mlt = (12 + np.degrees(np.arctan2(np.nanmedian(res['gsm'].reindex(times)['Y']),
                                      np.nanmedian(res['gsm'].reindex(times)['X']))) / 15) % 24
    d_mp, d_bs = float(np.nanmedian(res['d_mp'])), float(np.nanmedian(res['d_bs']))
    mixed = ", ".join(f"{r} {100 * c / counts.sum():.0f} %" for r, c in zip(regions, counts)) \
        if len(regions) > 1 else ''
    r_e = "R<sub>E</sub>"
    rows = [("Region", f"<span class='word'><b>{main_reg}</b></span>")]
    if near:
        rows.append(("Boundary", f"<span class='word'>Near the {near}</span>"))
    if mixed:
        rows.append(("Time in each region", f"<span class='word'>{mixed}</span>"))
    rows += [("Position GSE", f"X {np.nanmedian(pos[:, 0]):.1f}, Y {np.nanmedian(pos[:, 1]):.1f}, "
                              f"Z {np.nanmedian(pos[:, 2]):.1f} {r_e}"),
             ("Distance, local time", f"{r_med:.1f} {r_e}, {mlt:.1f} h MLT"),
             ("Magnetopause", f"{abs(d_mp):.1f} {r_e} {'outside' if d_mp > 0 else 'inside'}")]
    if np.isfinite(d_bs):
        rows.append(("Bow shock", f"{abs(d_bs):.1f} {r_e} {'upstream' if d_bs > 0 else 'downstream'}"))
    fgm = next((df for k, df in datasets.items() if df.attrs.get('instrument') == 'FGM'
                and str(df.attrs.get('probe', probe)) == probe and 'Bt' in df), None)
    b_imf = float(np.nanmedian(up['B'])) if 'B' in up else np.nan
    if fgm is not None and np.isfinite(b_imf) and b_imf > 0:
        rows.append(("|B| / |B<sub>IMF</sub>|", f"{np.nanmedian(fgm['Bt']) / b_imf:.2g}"))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f"#### MMS{probe} Position")
        st.markdown(_table_html(rows), unsafe_allow_html=True)
        st.caption("Region from the model boundaries below. Near means within the model scatter of a "
                   "boundary, 1 R_E for the magnetopause and 1.5 R_E for the bow shock. Distances are the "
                   "shortest ones to the model surfaces. |B| / |B_IMF| is about 1 in the solar wind and grows "
                   "to 2 to 4 across the bow shock, more in the pile-up region at the magnetopause.")
    with c2:
        st.markdown("#### Upstream Solar Wind (OMNI)")
        if res.get('nominal'):
            st.caption("No OMNI data for this interval yet.")
        else:
            st.markdown(_table_html(_omni_rows(res, up)), unsafe_allow_html=True)
            st.caption("Medians over the interval of 1-min OMNI data, time-shifted to the bow shock nose "
                       "(King and Papitashvili 2005). The cone angle is between the IMF and the Sun-Earth "
                       "line; below about 45° the subsolar shock is quasi-parallel and a foreshock forms "
                       "upstream of it.")

    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])

    # --- Position against the boundaries ----------------------------------------
    st.markdown("#### Position Against the Model Boundaries")
    pdyn, bz = float(np.nanmedian(up['Pdyn'])), float(np.nanmedian(up['Bz_GSM']))
    nose = float(np.nanmedian(res['nose']))
    th = np.linspace(0, np.radians(150), 300)
    r_mp = shue_magnetopause(th, pdyn, bz)
    phi = np.linspace(-np.radians(150), np.radians(150), 600)
    r_bs = fairfield_bow_shock(phi, nose)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[r_mp * np.cos(th)][::-1].tolist() + (r_mp * np.cos(th)).tolist(),
                             y=(-r_mp * np.sin(th))[::-1].tolist() + (r_mp * np.sin(th)).tolist(),
                             mode='lines', name='Magnetopause (Shue et al. 1998)',
                             line=dict(color=_REGION_COLORS['Magnetosphere'], width=2)))
    fig.add_trace(go.Scatter(x=r_bs * np.cos(phi), y=r_bs * np.sin(phi), mode='lines',
                             name='Bow shock (Fairfield 1971, scaled)',
                             line=dict(color=_REGION_COLORS['Solar wind'], width=2)))
    track = res['gse']
    rho = np.sign(track['Y'].where(track['Y'] != 0, 1)) * np.hypot(track['Y'], track['Z'])
    fig.add_trace(go.Scatter(x=track['X'], y=rho, mode='lines', name=f'MMS{probe} orbit, ±{ORBIT_PAD_H} h',
                             line=dict(color='#444', width=2)))
    sel = (track.index >= t0) & (track.index <= t1)
    xs = track['X'][sel] if sel.any() else track['X'].reindex(times)
    ys = rho[sel] if sel.any() else rho.reindex(times)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines+markers', name='Loaded interval',
                             line=dict(color='#d62728', width=3), marker=dict(size=7, color='#d62728')))
    earth = _earth_image()
    if earth:  # drawn to scale, 1 R_E radius, day side towards the Sun (+X, left)
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2,
                             xanchor='center', yanchor='middle', sizing='stretch', layer='above')
    x_hi = max(nose + 5, float(np.nanmax(track['X'])) + 4)
    x_lo = min(-25.0, float(np.nanmin(track['X'])) - 4)
    y_lim = max(25.0, float(np.nanmax(np.abs(rho))) + 4)
    lab_style(fig, height=560, xtitle="X GSE [R<sub>E</sub>]",
              ytitle="±√(Y² + Z²) GSE [R<sub>E</sub>], sign of Y",
              title=f"MMS{probe} | {t0:%d %B %Y} | P<sub>dyn</sub> {pdyn:.2f} nPa, B<sub>z</sub> {bz:.1f} nT")
    fig.update_xaxes(range=[x_hi, x_lo], scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-y_lim, y_lim], constrain='domain')
    st.plotly_chart(auto_legend(fig, width=900), width="stretch", config=PLOTLY_CONFIG)
    st.caption(
        "The magnetopause is the Shue et al. (1998) model for the upstream P_dyn and B_z (GSM). The bow shock is "
        "the Fairfield (1971) average surface scaled so its nose matches the OMNI bow shock nose (Farris and "
        "Russell 1994 standoff distance). Both surfaces are taken as rotationally symmetric about the X axis. "
        "Distances are the shortest ones from the spacecraft to each surface. The models scatter by about "
        "1 R_E (magnetopause) and 1.5 R_E (bow shock): near a boundary, check the region in the data, for "
        "example the ion spectrogram or |B| / |B_IMF|.")
    if len(times) > 2:
        figd = go.Figure()
        figd.add_trace(go.Scatter(x=times, y=res['d_mp'], mode='lines+markers', name='To the magnetopause',
                                  line=dict(color=_REGION_COLORS['Magnetosphere'])))
        if np.isfinite(res['d_bs']).any():
            figd.add_trace(go.Scatter(x=times, y=res['d_bs'], mode='lines+markers', name='To the bow shock',
                                      line=dict(color=_REGION_COLORS['Solar wind'])))
        figd.add_hline(y=0, line=dict(color='black', width=1))
        lab_style(figd, height=320, xtitle="Epoch [UTC]", ytitle="Distance [R<sub>E</sub>]")
        st.plotly_chart(auto_legend(figd, width=1100), width="stretch", config=PLOTLY_CONFIG)
        st.caption("Shortest distance to each model surface; positive outside the magnetopause, or upstream "
                   "of the bow shock.")

    if not res.get('nominal'):
        _render_omni(res, up, trange)

    # --- Tsyganenko model field -------------------------------------------------
    if not res.get('nominal'):
        st.markdown("#### Model Magnetic Field (IGRF and Tsyganenko T96)")
        _render_t96(datasets, res, probe, up)


@st.cache_resource(show_spinner=False)
def _earth_image() -> str:
    """assets/earth.png mirrored so the day side faces left (+X on a reversed axis), as a data URI."""
    import base64
    import io
    from pathlib import Path
    from PIL import Image, ImageOps
    path = Path(__file__).parent / 'assets' / 'earth.png'
    if not path.exists():
        return ''
    im = ImageOps.mirror(Image.open(path).convert('RGBA')).resize((160, 160), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _table_html(rows) -> str:
    return ("<table class='lab-stats'>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
            + "</table>")


def _omni_rows(res, up):
    """Interval medians of the upstream solar wind, as (label, value with unit) rows."""
    med = up.median(numeric_only=True)

    def f(key, fmt, unit=''):
        v = med.get(key, np.nan)
        return (format(v, fmt) + (f" {unit}" if unit else '')) if np.isfinite(v) else "n/a"
    cone = np.degrees(np.arccos(np.clip(abs(med.get('Bx', np.nan)) / med.get('B', np.nan), 0, 1)))
    nose = float(np.nanmedian(res['nose']))
    return [("|B|", f('B', '.1f', 'nT')),
            ("B<sub>y</sub>, B<sub>z</sub> GSM", f"{f('By_GSM', '.1f')}, {f('Bz_GSM', '.1f', 'nT')}"),
            ("Cone angle", f"{cone:.0f}°" if np.isfinite(cone) else "n/a"),
            ("Speed", f('V', '.0f', 'km/s')),
            ("Density", f('n', '.1f', 'cm<sup>−3</sup>')),
            ("Dynamic pressure", f('Pdyn', '.2f', 'nPa')),
            ("Proton β", f('beta', '.2g')),
            ("Alfvén, magnetosonic Mach", f"{f('M_A', '.1f')}, {f('M_ms', '.1f')}"),
            ("SYM-H", f('SYM_H', '.0f', 'nT')),
            ("Bow shock nose", f"{nose:.1f} R<sub>E</sub>" if np.isfinite(nose) else "n/a")]


def _render_omni(res, up, trange):
    """OMNI time series around the interval."""
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plots import lab_style, PLOTLY_CONFIG
    st.markdown("#### Solar Wind Around the Interval")
    o = res['omni']
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    panels = [("B [nT]", [('B', '|B|', 'black'), ('Bz_GSM', 'B<sub>z</sub> GSM', '#d62728'),
                          ('By_GSM', 'B<sub>y</sub> GSM', '#1f77b4')]),
              ("V [km/s]", [('V', 'V', 'black')]),
              ("n [cm⁻³]", [('n', 'n', 'black')]),
              ("P<sub>dyn</sub> [nPa]", [('Pdyn', 'P<sub>dyn</sub>', 'black')]),
              ("Mach", [('M_A', 'M<sub>A</sub>', 'black'), ('M_ms', 'M<sub>ms</sub>', '#d62728')]),
              ("SYM-H [nT]", [('SYM_H', 'SYM-H', 'black')])]
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.025)
    for i, (ytitle, series) in enumerate(panels, start=1):
        for col, name, colr in series:
            if col in o:
                fig.add_trace(go.Scattergl(x=o.index, y=o[col], mode='lines', name=name,
                                           line=dict(color=colr, width=1.2), showlegend=len(series) > 1),
                              row=i, col=1)
        fig.add_vrect(x0=t0, x1=t1, fillcolor='#3566d6', opacity=0.25, line_width=0, row=i, col=1)
    lab_style(fig, height=760)
    for i, (ytitle, _) in enumerate(panels, start=1):  # after lab_style, which resets the titles
        fig.update_yaxes(title_text=ytitle, title_font=dict(size=13), row=i, col=1)
    fig.update_layout(legend=dict(orientation='h', y=1.01, x=1, xanchor='right', yanchor='bottom'),
                      margin=dict(t=50))
    fig.update_xaxes(title_text="Epoch [UTC]", row=len(panels), col=1)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    if len(o):
        st.caption(f"1-min OMNI, {o.index[0]:%d %B %Y %H:%M} to {o.index[-1]:%d %B %Y %H:%M} UTC. "
                   "The shaded band is the loaded interval.")


def _render_t96(datasets, res, probe, up):
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plots import lab_style, PLOTLY_CONFIG
    from physics import T96_VALID
    times = res['times']
    if len(times) > 400:
        times = times[np.linspace(0, len(times) - 1, 400).astype(int)]
    gsm = res['gsm'].reindex(times, method='nearest', tolerance=pd.Timedelta(seconds=20)).to_numpy()
    upt = up.reindex(times)
    try:
        model = _t96_cached(times.values, gsm, upt['Pdyn'].to_numpy(), upt['SYM_H'].to_numpy(),
                            upt['By_GSM'].to_numpy(), upt['Bz_GSM'].to_numpy())
    except ImportError:
        st.info("The geopack package is not installed, so the model field is not available.")
        return
    med = upt.median(numeric_only=True)
    labels = {'Pdyn': 'P_dyn', 'SYM_H': 'SYM-H', 'By_GSM': 'B_y', 'Bz_GSM': 'B_z'}
    out = [f"{labels[k]} {med[k]:.3g} (fitted {lo:g} to {hi:g})" for k, (lo, hi) in T96_VALID.items()
           if np.isfinite(med.get(k, np.nan)) and not (lo <= med[k] <= hi)]
    reg = pd_mode(res['region'])
    if reg != 'Magnetosphere':
        st.caption(f"The spacecraft is in the {reg.lower()}: T96 describes the field inside the magnetopause "
                   "only, so the comparison below is not meaningful here.")
    if out:
        st.warning("Upstream conditions outside the T96 fitting range: " + "; ".join(out) + ".")
    fgm = next((df for k, df in datasets.items() if df.attrs.get('instrument') == 'FGM'
                and str(df.attrs.get('probe', probe)) == probe and {'Bx', 'By', 'Bz'} <= set(df.columns)), None)
    coord = (fgm.attrs.get('coord') or '').lower() if fgm is not None else 'gsm'
    if coord not in ('gse', 'gsm'):
        st.caption(f"FGM is loaded in {coord.upper()}; load it in GSE or GSM to compare with the model.")
        coord = 'gsm'
        fgm = None
    b_mod = model[coord]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03)
    colors = ['#1f77b4', '#2ca02c', '#d62728', 'black']
    names = ['B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|']
    obs = None
    if fgm is not None:
        obs = fgm[['Bx', 'By', 'Bz']].resample('30s').mean()
        obs = obs.reindex(obs.index.union(times)).interpolate(method='time', limit_area='inside').reindex(times)
        obs = obs.to_numpy()
    for i in range(4):
        m = b_mod[:, i] if i < 3 else np.linalg.norm(b_mod, axis=1)
        if obs is not None:
            ob = obs[:, i] if i < 3 else np.linalg.norm(obs, axis=1)
            fig.add_trace(go.Scatter(x=times, y=ob, mode='lines', name='FGM (30 s means)',
                                     line=dict(color=colors[i], width=1.6), showlegend=i == 0,
                                     legendgroup='obs'), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=times, y=m, mode='lines', name='IGRF + T96',
                                 line=dict(color=colors[i], width=1.6, dash='dash'), showlegend=i == 0,
                                 legendgroup='mod'), row=i + 1, col=1)
    lab_style(fig, height=640)
    for i in range(4):
        fig.update_yaxes(title_text=f"{names[i]} {coord.upper()} [nT]" if i < 3 else "|B| [nT]",
                         title_font=dict(size=13), row=i + 1, col=1)
    fig.update_layout(legend=dict(orientation='h', y=1.01, x=1, xanchor='right', yanchor='bottom'),
                      margin=dict(t=50))
    fig.update_xaxes(title_text="Epoch [UTC]", row=4, col=1)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    if obs is not None:
        d = obs - b_mod
        st.caption(f"Median ΔB = B_FGM − B_model: x {np.nanmedian(d[:, 0]):.1f}, y {np.nanmedian(d[:, 1]):.1f}, "
                   f"z {np.nanmedian(d[:, 2]):.1f} nT; |ΔB| {np.nanmedian(np.linalg.norm(d, axis=1)):.1f} nT. "
                   f"Dipole tilt {np.nanmedian(model['tilt']):.1f}°.")
    else:
        st.caption("Load FGM for this spacecraft to compare the model with the measured field.")
    st.caption("IGRF internal field plus the T96 external field (Tsyganenko 1995; Tsyganenko and Stern 1996), "
               "driven by the OMNI dynamic pressure, B_y and B_z (GSM) and SYM-H in place of Dst, computed with "
               "the geopack package at the MEC positions (30 s).")


@st.cache_data(show_spinner="Computing the T96 model field", ttl=3600, max_entries=8)
def _t96_cached(times, gsm, pdyn, symh, by, bz):
    from physics import tsyganenko_t96
    return tsyganenko_t96(times, gsm, pdyn, symh, by, bz)


def render_psd_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from physics import spectral_breaks, fit_range, name_range, find_target_alpha_range, RANGE_TYPICAL
    from plots import psd_ranges_plot, PSD_CONFIG
    st.markdown("### Power Spectral Density (PSD)")
    valid = _valid(datasets)
    keys = list(valid)
    c1, c2 = st.columns(2)
    key = c1.selectbox("Dataset", keys, key="psd_dataset") if len(keys) > 1 else keys[0]
    df = valid[key]
    comps = _components(df)
    var_opts = (["Trace"] if len(comps) >= 2 else []) + list(df.columns)
    if st.session_state.get("psd_col") not in var_opts:
        st.session_state["psd_col"] = var_opts[0]
    col = c2.selectbox("Variable", var_opts, key="psd_col",
                       format_func=lambda v: "Trace (sum of components)" if v == "Trace" else _col_name(v))
    try:
        with _timed("PSD compute", st.session_state.get("perf_telemetry", False)):
            psd = _psd_of(df, col, _fs_override(df, info))
    except Exception as e:
        st.error(f"PSD computation failed: {e}")
        return
    f, p = psd.frequencies, psd.power
    ok = (f > 0) & np.isfinite(p) & (p > 0)
    f, p = f[ok], p[ok]
    if len(f) < 10:
        st.error("Too few frequencies for a spectrum. Load a longer interval.")
        return
    f_lo_data, f_hi_data = float(f[0]), float(f[-1])

    plasma = _plasma_params(info)
    ion_f = electron_f = None
    if plasma:
        prm = plasma[1]
        # The ion break sits at the larger of ρ_i and d_i (Chen et al. 2014), so at the lower frequency
        ion_f = min(prm['Taylor frequency of ρ_i'][0], prm['Taylor frequency of d_i'][0])
        # The electron break is observed at ρ_e (Alexandrova et al. 2012; Sahraoui et al. 2013)
        electron_f = prm['Taylor frequency of ρ_e'][0]
        if not (electron_f and np.isfinite(electron_f)):
            electron_f = prm['Taylor frequency of d_e'][0]
    f_corr = _corr_freq(df, col)

    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    mode = c1.segmented_control("Spectral Ranges", ["Automatic", "Manual", "Target Index", "None"],
                                default="Automatic", key="psd_fit_mode") or "None"
    refs = c2.checkbox("Reference Slopes", key="psd_refs", help="−5/3 and −8/3 guide lines")
    mark = c3.checkbox("Mark Plasma Scales", value=True, key="pp_mark",
                       help="Gyrofrequency, lower hybrid frequency and the Taylor-shifted ion and electron scales")

    ranges = []
    if mode == "Automatic":
        a1, a2, a3 = st.columns(3)
        k = a1.number_input("Up to N Ranges", 1, 5, 4, key="psd_nranges",
                            help="The best number up to N is chosen by the Bayesian information criterion")
        lo_txt = a2.text_input("Fit From [Hz]", "", key="psd_auto_lo", placeholder=f"{f_lo_data:.3g}")
        hi_txt = a3.text_input("Fit To [Hz]", "", key="psd_auto_hi", placeholder=f"{f_hi_data:.3g}",
                               help="Leave out the highest frequencies when the instrument noise floor shows")
        try:
            lo = float(lo_txt) if lo_txt.strip() else None
            hi = float(hi_txt) if hi_txt.strip() else None
            ranges = spectral_breaks(f, p, max_ranges=int(k), f_lo=lo, f_hi=hi)
        except ValueError as e:
            st.error(f"Fit range: {e}")
    elif mode == "Manual":
        auto = spectral_breaks(f, p, max_ranges=3)
        default = ", ".join(f"{b:.3g}" for b in [auto[0][0]] + [r[1] for r in auto]) if auto else ""
        txt = st.text_input("Range Boundaries [Hz]", default, key="psd_bounds",
                            help="Comma-separated frequencies. Each pair of neighbours is one range, so ranges "
                                 "touch but never overlap. Example: 0.01, 0.3, 3, 30 gives three ranges.")
        try:
            b = [x for x in _parse_freqs(txt) if f_lo_data <= x <= f_hi_data]
            if len(b) < 2:
                st.error(f"Give at least two frequencies between {f_lo_data:.3g} and {f_hi_data:.3g} Hz")
            ranges = list(zip(b[:-1], b[1:]))
        except ValueError:
            st.error("Boundaries must be numbers separated by commas")
    elif mode == "Target Index":
        alpha_t = st.number_input("Target Spectral Index α", -6.0, 0.0, -5 / 3, 0.1, format="%.2f",
                                  key="psd_target_alpha",
                                  help="Finds the widest range whose local slope stays near this value")
        try:
            lo, hi, _ = find_target_alpha_range(f, p, alpha_t)
            ranges = [(float(lo), float(hi))]
        except Exception as e:
            st.error(f"No range found: {e}")

    fits = []
    for i, (lo, hi) in enumerate(ranges):
        try:
            a, err, amp = fit_range(f, p, lo, hi)
        except ValueError:
            continue
        fits.append(dict(lo=lo, hi=hi, alpha=a, err=err, amp=amp))
    for i, fit in enumerate(fits):
        fit['name'] = name_range(fit['alpha'], fit['lo'], fit['hi'], i, len(fits), f_corr, ion_f,
                                 electron_f, fits[i - 1]['alpha'] if i else None,
                                 psd.sampling_frequency / 2) if mode != "Target Index" else "Fit"

    scales = []
    if mark and plasma:
        scales = [(lbl, plasma[1][name][0]) for name, lbl in _SCALE_MARKS]
    if mark and f_corr and f_corr > f_lo_data:
        scales = [('1/2πτ<sub>c</sub>', f_corr)] + scales
    if mark and plasma:
        mach = plasma[1]['Alfvén Mach number V/V_A'][0]
        if mach < 2:
            st.caption(f"V/V_A = {mach:.2g}: Taylor's hypothesis is unreliable, so the ρ and d markers "
                       "are rough guides only.")
    elif mark and _plasma_probe(info):
        st.caption("Plasma scales are not computed yet for this interval.")
        _compute_plasma_button(info, "pp_compute_psd", "Compute Plasma Parameters (Downloads FPI Moments)")

    probe = _probe_of(df, info)
    coord = (df.attrs.get('coord') or '').upper() if df.attrs.get('kind') == 'vector' else ''
    title = _interval_title(probe, f"{df.attrs.get('instrument', key)} {_var_label(df, col)}", coord, df.index)
    units = _psd_unit(_unit_of(key, df))
    fig = psd_ranges_plot(f, p, units, fits, scales=scales, title=title, show_refs=refs)
    n_valid = int(np.isfinite(df[comps[0] if col == "Trace" else col].values).sum())
    n_seg_m = max(1, int((n_valid - psd.nperseg) / (psd.nperseg / 2)) + 1) if n_valid > psd.nperseg else 1
    methods = (f"The power spectral density of the {_var_label(df, col)} was computed from "
               f"{_data_sentence(key, df, info)} with Welch's method: Hann window, {psd.nperseg:,}-sample segments "
               f"overlapping by half, each linearly detrended, about {n_seg_m:,} segments averaged "
               f"(sampling {psd.sampling_frequency:.4g} Hz, resolution {psd.sampling_frequency / psd.nperseg:.3g} Hz).")
    if fits:
        methods += (" Spectral indices were fitted by least squares in log–log space on the spectrum averaged in 20 "
                    "logarithmic bins per decade, over " + "; ".join(
                        f"{x['lo']:.3g}–{x['hi']:.3g} Hz (α = {x['alpha']:.2f} ± {x['err']:.2f})".replace('-', '−') for x in fits) + ".")
    _show(fig, "psd", methods, PSD_CONFIG)

    if fits:
        rows = []
        for i, fit in enumerate(fits):
            rows.append({'Range': fit['name'], 'From [Hz]': f"{fit['lo']:.3g}", 'To [Hz]': f"{fit['hi']:.3g}",
                         'Width [decades]': f"{np.log10(fit['hi'] / fit['lo']):.2f}",
                         'Spectral Index α': f"{fit['alpha']:.2f} ± {fit['err']:.2f}",
                         'Typical α': RANGE_TYPICAL.get(fit['name'], '')})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if len(fits) > 1:
            breaks = [fit['lo'] for fit in fits[1:]]
            txt = ", ".join(f"{b:.3g} Hz" for b in breaks)
            if plasma:
                prm = plasma[1]
                refs_f = {'ρ_i': prm['Taylor frequency of ρ_i'][0], 'd_i': prm['Taylor frequency of d_i'][0],
                          'd_e': prm['Taylor frequency of d_e'][0], 'ρ_e': prm['Taylor frequency of ρ_e'][0],
                          'f_ci': prm['Ion gyrofrequency f_ci'][0]}
                near = []
                for b in breaks:
                    n_, fv = min(refs_f.items(), key=lambda kv: abs(np.log10(b / kv[1])))
                    near.append(f"{b:.3g} Hz ≈ {b / fv:.2g} × f({n_})")
                txt = "; ".join(near)
            st.caption(f"Spectral breaks: {txt}")
        st.caption("Ranges are fitted on the spectrum averaged in 20 log-spaced bins per decade, so every "
                   "decade weighs the same; ± is the standard error of the slope.")
        if mode != "Target Index":
            st.caption(_RANGE_RULES + ("" if ion_f else
                       " Compute the plasma parameters to name the ranges: without the ion and electron "
                       "scales they are only numbered."))
    n = int(np.isfinite(df[comps[0] if col == "Trace" else col].values).sum())
    n_seg = max(1, int((n - psd.nperseg) / (psd.nperseg / 2)) + 1) if n > psd.nperseg else 1
    st.markdown(
        f"<div class='psd-details'><b>Spectrum details.</b> {_dataset_line(key, df, info)}"
        f"{f', {coord}' if coord else ''}<br>"
        f"Welch (1967) method: Hann window, {psd.nperseg:,}-sample segments overlapping by half, "
        f"about {n_seg:,} segments averaged, sampling {psd.sampling_frequency:.4g} Hz, "
        f"resolution Δf = {psd.sampling_frequency / psd.nperseg:.3g} Hz, "
        f"{f_lo_data:.3g} to {f_hi_data:.3g} Hz</div>",
        unsafe_allow_html=True)
    if df.attrs.get('label') == 'B' and len(comps) == 3:
        _render_anisotropy(key, df, comps, info, plasma, psd, scales, probe, coord)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _anisotropy(values: np.ndarray):
    from physics import variance_anisotropy
    return variance_anisotropy(values)


def _render_anisotropy(key, df, comps, info, plasma, psd, scales, probe, coord):
    """Variance anisotropy, compressibility and θ_BV under the spectrum; the scale-dependent
    anisotropy spectrum only on request."""
    import plotly.graph_objects as go
    from physics import angle_deg, field_aligned, log_bin_spectrum
    from plots import lab_style, auto_legend, PSD_CONFIG
    st.markdown("#### Anisotropy")
    values = np.ascontiguousarray(df[comps].to_numpy(dtype=np.float64))
    a = _anisotropy(values)
    theta, note = None, ""
    if plasma and plasma[0].get('v_vec') is not None:
        b_mean = a['e_par'] if coord == 'GSE' else plasma[0]['b_vec']
        theta = angle_deg(b_mean, plasma[0]['v_vec'])
        if theta >= 60:
            note = ("The flow is close to perpendicular to the field, so the spacecraft samples mostly k⊥: "
                    "the spectral index is that of the perpendicular spectrum, near −5/3 in the inertial range.")
        elif theta <= 30:
            note = ("The flow is close to parallel to the field, so the spacecraft samples mostly k∥, where "
                    "critical balance predicts a steeper spectrum near −2 (Horbury et al. 2008; Podesta 2009). "
                    "A steeper index here does not mean a different cascade.")
        else:
            note = ("At intermediate θ_BV the spacecraft samples a mixture of k⊥ and k∥: the index lies between the "
                    "perpendicular (≈ −5/3) and parallel (≈ −2) values (Horbury et al. 2008; Chen et al. 2011).")
    rows = [("Variance anisotropy σ²<sub>⊥</sub>/σ²<sub>∥</sub>", f"{a['A']:.3g}"),
            ("Compressibility σ²(|B|)/Σσ²(B<sub>i</sub>)", f"{a['C']:.3g}"),
            ("δB/B₀", f"{a['dB_B0']:.3g}"),
            ("|⟨B⟩|", f"{a['B0']:.3g} nT"),
            ("θ<sub>BV</sub> (mean field to mean ion flow)", f"{theta:.0f}°" if theta is not None
             else "<span class='word'>needs the plasma parameters</span>")]
    c1, c2 = st.columns([2, 3])
    c1.markdown(_table_html(rows), unsafe_allow_html=True)
    c2.caption("Fluctuations about the interval mean field ⟨B⟩. σ²⊥/σ²∥ is 2 for isotropic fluctuations and "
               "≫ 2 for transverse, Alfvénic ones; the solar wind typically gives about 10 (Belcher and Davis 1971; "
               "Smith et al. 2006). The compressibility is near 0 for incompressible, Alfvénic fluctuations "
               "and rises with compressive (slow or mirror mode) content. " + note)
    if not st.toggle("Anisotropy Spectrum", key="psd_aniso",
                     help="Power across and along ⟨B⟩ against frequency (two more spectra)"):
        return
    e_par, e1, e2 = field_aligned(values)
    t = df.index.values.astype('datetime64[ns]')
    fs = _fs_override(df, info)
    p_par = cached_psd(values @ e_par, t, fs)
    p_perp = cached_psd(values @ e1, t, fs).power + cached_psd(values @ e2, t, fs).power
    f = p_par.frequencies
    ok = (f > 0) & (p_par.power > 0) & (p_perp > 0)
    lf, lpar = log_bin_spectrum(f[ok], p_par.power[ok])
    _, lperp = log_bin_spectrum(f[ok], p_perp[ok])
    fb = 10 ** lf
    ratio, comp = 10 ** (lperp - lpar), 10 ** lpar / (10 ** lpar + 10 ** lperp)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fb, y=ratio, mode='lines', name="P<sub>⊥</sub>/P<sub>∥</sub>",
                             line=dict(color='black', width=2)))
    fig.add_trace(go.Scatter(x=fb, y=comp, mode='lines', name="P<sub>∥</sub>/(P<sub>∥</sub> + P<sub>⊥</sub>)",
                             line=dict(color='#d62728', width=1.6)))
    fig.add_hline(y=2, line=dict(color='#888', dash='dash', width=1))
    for lbl, fv in scales:
        if fb[0] <= fv <= fb[-1]:
            fig.add_vline(x=fv, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(fv), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=420, xtitle="Frequency [Hz]", ytitle="Ratio", logx=True, logy=True,
              title=_interval_title(probe, "Anisotropy of B", coord, df.index))
    fig.update_yaxes(dtick=None)
    methods = (f"The magnetic fluctuations from MMS{probe} {df.attrs.get('instrument', '')} {_period(df)} were "
               f"projected on the direction of the interval mean field and two directions perpendicular to it. "
               f"Spectra of each projection were computed with Welch's method (Hann window, {psd.nperseg:,}-sample "
               f"segments overlapping by half, linear detrending) and averaged in 20 logarithmic bins per decade; "
               f"P⊥ is the sum of the two perpendicular spectra. The dashed line marks P⊥/P∥ = 2, isotropy.")
    _show(auto_legend(fig, width=900), "anisotropy_spectrum", methods, PSD_CONFIG)
    st.caption("P⊥/P∥ above 2: transverse fluctuations dominate at that frequency. The compressive fraction "
               "P∥/(P∥ + P⊥) often rises through the ion range, where kinetic Alfvén fluctuations become "
               "compressive (Kiyani et al. 2013; Chen and Boldyrev 2017). One global mean field is used, so "
               "low frequencies mix in the rotation of the field itself.")


_RANGE_RULES = (
    "Ranges are named from where they sit, not from their slope: energy-containing below "
    "1/2πτ_c (τ_c, the correlation time), inertial up to the ion break at the Taylor-shifted "
    "frequency of the larger of ρ_i and d_i (Chen et al. 2014), sub-ion up to the electron break at "
    "the Taylor-shifted frequency of ρ_e, sub-electron above (Alexandrova et al. 2009, 2012; Sahraoui et al. "
    "2010, 2013; Kiyani et al. 2015). "
    "A range with no clear majority on one side of a break is a transition. A range starting above "
    "0.4 of the Nyquist frequency is instrument roll-off. Typical α are for the magnetic field.")


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _corr_freq_cached(values: np.ndarray, dt: float):
    from physics import correlation_time
    tau = correlation_time(values, dt)
    return 1.0 / (2 * np.pi * tau) if np.isfinite(tau) and tau > 0 else None


def _corr_freq(df, col):
    """1/(2π τ_c) of the variable (all components for the trace), or None."""
    cols = _components(df) if col == "Trace" else [col]
    x = df[cols].to_numpy(dtype=np.float64)
    if len(x) > 400_000:  # the 1/e crossing does not need full cadence
        step = len(x) // 200_000
        x = x[::step]
    else:
        step = 1
    dt = float(np.median(np.diff(df.index.values[::step]).astype('timedelta64[ns]').astype(np.int64))) / 1e9
    return _corr_freq_cached(x, dt) if dt > 0 else None


# ============================================================================
# Wavelet spectrogram
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _wavelet(values: np.ndarray, dt: float, f_lo: float, f_hi: float, n_freq: int):
    from physics import morlet_cwt_power, cone_of_influence
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    return freqs, morlet_cwt_power(values, dt, freqs), cone_of_influence(len(values), dt)


def render_wavelet_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from plots import wavelet_figure, PLOTLY_CONFIG, COMPONENT_COLORS
    st.markdown("### Wavelet Spectrogram")
    lines = _lines(datasets)
    if not lines:
        st.info("Wavelet spectrograms need a time series (B, E, V); energy spectrograms are already time-frequency.")
        return
    # Fields first: they are what this view is for
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    c1, c2, c3 = st.columns([2, 2, 1])
    key = c1.selectbox("Dataset", keys, key="wav_dataset") if len(keys) > 1 else keys[0]
    df = lines[key]
    comps = _components(df)
    opts = (["Trace"] if len(comps) >= 2 else []) + list(df.columns)
    if st.session_state.get("wav_col") not in opts:
        st.session_state["wav_col"] = opts[0]
    col = c2.selectbox("Variable", opts, key="wav_col",
                       format_func=lambda v: "Trace (sum of components)" if v == "Trace" else _col_name(v))
    n_freq = c3.number_input("Frequencies", 30, 160, 80, 10, key="wav_nf")

    cols = comps if col == "Trace" else [col]
    _, grid, dt0 = _on_grid(df, cols)
    n_grid = len(grid)
    t_ns = df.index.values.astype('datetime64[ns]').astype('int64')
    limit = 1 << 16
    factor = int(np.ceil(n_grid / limit))
    if factor > 1:
        n_keep = n_grid // factor * factor
        with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore', RuntimeWarning)
            values = np.nanmean(grid[:n_keep].reshape(-1, factor, len(cols)), axis=1)
    else:
        values = grid
    times = pd.to_datetime(t_ns[0] + (np.arange(len(values)) * factor + (factor - 1) / 2) * dt0 * 1e9)
    dt = dt0 * factor
    duration = len(values) * dt
    f_nyq = 0.5 / dt
    f_lo_default = max(1.0 / (duration / 2), 4 / duration)
    o1, o2, o3, o4 = st.columns(4)
    f_lo = o1.number_input("Lowest Frequency [Hz]", value=float(f"{f_lo_default:.3g}"),
                           min_value=float(f"{1 / duration:.3g}"), format="%.4g", key=f"wav_flo_{key}")
    f_hi = o2.number_input("Highest Frequency [Hz]", value=float(f"{f_nyq * 0.8:.3g}"),
                           max_value=float(f_nyq), format="%.4g", key=f"wav_fhi_{key}")
    normalize = o3.checkbox("Relative to Mean", key="wav_norm",
                            help="Divide each frequency by its time average, so short wave bursts stand out")
    mark = o4.checkbox("Mark f_ci, f_LH, f_ce", value=True, key="wav_mark")
    if f_hi <= f_lo:
        st.error("The highest frequency must be above the lowest")
        return
    try:
        with st.spinner("Computing the wavelet transform"), _timed("Wavelet", st.session_state.get("perf_telemetry", False)):
            freqs, power, coi = _wavelet(np.ascontiguousarray(values, dtype=np.float64), float(dt),
                                         float(f_lo), float(f_hi), int(n_freq))
    except Exception as e:
        st.error(f"Wavelet transform failed: {e}")
        return
    gap = ~np.all(np.isfinite(values), axis=1)
    if gap.any():
        power = power.copy()
        power[:, gap] = np.nan
    hlines = []
    plasma = _plasma_params(info)
    if mark and plasma:
        prm = plasma[1]
        hlines = [('f<sub>ci</sub>', prm['Ion gyrofrequency f_ci'][0]),
                  ('f<sub>LH</sub>', prm['Lower hybrid frequency f_LH'][0]),
                  ('f<sub>ce</sub>/2', prm['Electron gyrofrequency f_ce'][0] / 2),
                  ('f<sub>ce</sub>', prm['Electron gyrofrequency f_ce'][0])]
    elif mark and _plasma_probe(info):
        st.caption("Frequencies f_ci, f_LH and f_ce need the plasma parameters of this interval.")
        _compute_plasma_button(info, "pp_compute_wav")
    plot_df = _subsampled(key, df, min(subsample_pts, 20_000))
    series_cols = [c for c in df.columns if c in cols or str(c).lower() in ('bt', 'et', 'vt')]
    series = [(f"|{df.attrs.get('label', '')}|" if str(c).lower() in ('bt', 'et', 'vt') else str(c), plot_df[c],
               '#000000' if str(c).lower() in ('bt', 'et', 'vt') else COMPONENT_COLORS[i % 3])
              for i, c in enumerate(series_cols)]
    probe = _probe_of(df, info)
    coord = (df.attrs.get('coord') or '').upper() if df.attrs.get('kind') == 'vector' else ''
    unit = df.attrs.get('unit', '')
    fig = wavelet_figure(times, freqs, power, coi, series=series,
                         series_label=f"{df.attrs.get('label', key)} {coord}".strip(), unit=unit,
                         psd_units=_psd_unit(_unit_of(key, df)), hlines=hlines, normalize=normalize,
                         title=_interval_title(probe, f"{df.attrs.get('instrument', key)} {_var_label(df, col)}",
                                               coord, df.index))
    methods = (f"The wavelet spectrogram of the {_var_label(df, col)} from {_data_sentence(key, df, info)} was computed "
               f"with the Morlet wavelet (ω₀ = 6; Torrence and Compo 1998) at {len(freqs)} logarithmically spaced "
               f"frequencies from {freqs.min():.3g} to {freqs.max():.3g} Hz"
               + (f", after averaging in blocks of {factor} samples ({1 / dt:.4g} samples/s)" if factor > 1 else "")
               + ". Power is scaled to a one-sided spectral density, 2Δt|W|²"
               + (", and divided by its time average at each frequency" if normalize else "")
               + "; values inside the cone of influence are shaded.")
    _show(fig, "wavelet", methods)
    st.caption(f"Morlet wavelet (ω₀ = 6, Torrence & Compo 1998), {len(freqs)} log-spaced frequencies. "
               f"Power is scaled to a one-sided PSD (2Δt|W|²), so it is comparable with the Welch spectrum. "
               f"Pale area: cone of influence, where edge effects reduce the power; data gaps are left blank. "
               + (f"Data averaged in blocks of {factor} samples to {1 / dt:.4g} samples/s before the transform. "
                  if factor > 1 else "")
               + _dataset_line(key, df, info))


def _on_grid(df, cols):
    """Columns on a uniform time grid at the median cadence, NaN in data gaps.

    Increments, PVI and wavelets assume equal spacing: without this, an increment
    across a gap would compare samples that are seconds apart instead of one step.
    Returns (times (DatetimeIndex), values (n, len(cols)), dt seconds).
    """
    import pandas as pd
    t_ns = df.index.values.astype('datetime64[ns]').astype('int64')
    dt = float(np.median(np.diff(t_ns[:20_000]))) / 1e9 if len(t_ns) > 1 else 1.0
    n = int(round((t_ns[-1] - t_ns[0]) / (dt * 1e9))) + 1
    if n > 3 * len(t_ns) + 10:       # irregular sampling: keep the samples as they are
        return df.index, df[cols].to_numpy(dtype=np.float64), dt
    grid = np.full((n, len(cols)), np.nan)
    slot = np.clip(np.round((t_ns - t_ns[0]) / (dt * 1e9)).astype(np.int64), 0, n - 1)
    grid[slot] = df[cols].to_numpy(dtype=np.float64)
    return pd.to_datetime(t_ns[0] + np.arange(n) * dt * 1e9), grid, dt


# ============================================================================
# PDF and moments
# ============================================================================

def _cadence(df) -> float:
    return float(np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9) if len(df) > 1 else float('nan')


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _ext_stats(values: np.ndarray, dt: float):
    from physics import extended_statistics
    return extended_statistics(values, dt)


def _turbulence_intensity(df, col, s: dict) -> list:
    """Rows for the turbulence intensity Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022, Eq. 2), in percent.

    For a vector field the meaningful form uses the total fluctuation and the mean field:
    Ti = 100 √(Σ σ_i²) / |⟨B⟩|. A single component often averages to near zero, where Ti
    loses its meaning, so it is then marked instead of printed as a huge number.
    """
    rows = []
    mean, std = s['mean'], s['std']
    if mean and abs(mean) > 0.2 * std:
        rows.append((f"Turbulence intensity Ti of {_col_name(col)}", f"{100 * std / abs(mean):.3g} %"))
    else:
        rows.append((f"Turbulence intensity Ti of {_col_name(col)}", "undefined: mean close to zero"))
    comps = _components(df)
    if df.attrs.get('kind') == 'vector' and len(comps) >= 3:
        v = df[comps[:3]].to_numpy(dtype=np.float64)
        v = v[np.all(np.isfinite(v), axis=1)]
        if len(v) > 3:
            b0 = float(np.linalg.norm(v.mean(axis=0)))
            db = float(np.sqrt(np.sum(v.var(axis=0, ddof=1))))
            sym = comps[0][:-1] or 'X'
            rows.append((f"Ti of the vector {sym} (all components)",
                         f"{100 * db / b0:.3g} %" if b0 > 0.2 * db else "undefined: mean field close to zero"))
    return rows


def _stats_html(s: dict, unit: str, extra: list | None = None) -> str:
    u = f" {unit}" if unit else ""
    g = lambda v: f"{v:.4g}"
    groups = [
        ("Location", [("Mean", g(s['mean']) + u), ("Median", g(s['median']) + u)]),
        ("Spread", [("Standard deviation σ", g(s['std']) + u), ("RMS", g(s['rms']) + u),
                    ("Interquartile range", g(s['iqr']) + u), ("Robust σ (1.4826 MAD)", g(s['mad']) + u)]),
    ]
    if extra:
        groups.append(("Turbulence Intensity", extra))
    groups += [
        ("Shape", [("Skewness", f"{s['skewness']:.3f} ± {s['skew_err']:.2f}"),
                   ("Flatness (kurtosis)", f"{s['flatness']:.3f} ± {s['flat_err']:.2f}"),
                   ("Excess kurtosis", f"{s['flatness'] - 3:.3f}")]),
        ("Range", [("Minimum", g(s['min']) + u), ("1st / 99th percentile", f"{g(s['p1'])} / {g(s['p99'])}"),
                   ("5th / 95th percentile", f"{g(s['p5'])} / {g(s['p95'])}"), ("Maximum", g(s['max']) + u)]),
        ("Sampling", [("Samples", f"{s['n']:,}"), ("Missing (NaN)", f"{s['n_nan']:,}"),
                      ("Correlation time τ_c", f"{s['tau_c']:.3g} s" if np.isfinite(s['tau_c']) else "longer than the interval"),
                      ("Independent samples T/τ_c", f"{s['n_eff']:.0f}" if np.isfinite(s['n_eff']) else "< 1"),
                      ("Standard error of the mean", g(s['sem']) + u if np.isfinite(s['sem']) else "n/a")]),
    ]
    body = ""
    for title, rows in groups:
        body += f"<tr class='grp'><td colspan='2'>{title}</td></tr>"
        body += "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"<table class='lab-stats'>{body}</table>"


_STATS_NOTE = ("Gaussian: skewness 0, flatness 3. Uncertainties of skewness and flatness are √(6/N) and √(24/N) "
               "with N = T/τ_c, the number of independent samples, not the raw sample count: neighbouring "
               "samples are correlated. τ_c is where the autocorrelation falls to 1/e.")
_TI_NOTE = (" Turbulence intensity Ti = 100 σ/|⟨x⟩| in percent (Fuchs et al. 2022, Phys. Fluids 34, 101801), "
            "the fluctuation level against the mean; for the vector field σ is the total over the components.")


def render_pdf_analysis(datasets: dict, info: dict, subsample_pts: int):
    import plotly.graph_objects as go
    from physics import compute_pdf_robust, kde_binned
    from plots import lab_style, auto_legend, PLOTLY_CONFIG
    st.markdown("### PDF and Moments")
    lines = _lines(datasets) or _valid(datasets)
    keys = list(lines)
    c1, c2, c3 = st.columns([2, 1, 1])
    key = c1.selectbox("Dataset", keys, key="pdf_dataset") if len(keys) > 1 else keys[0]
    df = lines[key]
    if st.session_state.get("pdf_col") not in list(df.columns):
        st.session_state["pdf_col"] = df.columns[0]
    col = c2.selectbox("Variable", list(df.columns), key="pdf_col", format_func=_col_name)
    quantity = c3.selectbox("Quantity", ["Values", "Increments"], key="pdf_quantity",
                            help="Increments δx(τ) = x(t + τ) − x(t). Their PDFs grow heavy tails at small τ "
                                 "in intermittent turbulence.")
    dt = _cadence(df)
    unit = _unit_of(key, df)
    raw = _on_grid(df, [col])[1][:, 0] if quantity == "Increments" else df[col].to_numpy(dtype=np.float64)
    if quantity == "Increments":
        lag = st.slider("Lag τ (samples)", 1, max(2, min(len(raw) // 10, 5000)), 1, key="pdf_lag")
        st.caption(f"τ = {lag * dt:.4g} s")
        x = raw[lag:] - raw[:-lag]
        name = f"δ{_col_name(col)}(τ)"
    else:
        x = raw
        name = _col_name(col)
    finite = x[np.isfinite(x)]
    if len(finite) < 10:
        st.error("Too few valid samples")
        return

    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True):
            r1, r2, r3, r4 = st.columns([1.4, 1, 1, 1])
            plot_type = r1.radio("Plot", ["Histogram", "Kernel Density", "Both"], horizontal=False, key="pdf_type")
            bins = r2.slider("Bins", 20, 300, 80, key="pdf_bins")
            logy = r3.checkbox("Log Y", value=True, key="pdf_logy")
            standard = r3.checkbox("Standardize", key="pdf_std", help="Plot (x − mean)/σ, so shapes can be compared")
            gauss = r4.checkbox("Gaussian", value=True, key="pdf_gauss", help="Gaussian with the same mean and σ")
            kernel, bw = 'gaussian', 1.0
            if plot_type != "Histogram":
                kernel = r4.selectbox("Kernel", ['gaussian', 'epanechnikov', 'tophat', 'linear', 'cosine',
                                                 'exponential'], key="pdf_kernel", format_func=str.capitalize)
                bw = r2.select_slider("Bandwidth ×", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], value=1.0, key="pdf_bw",
                                      help="Multiplies Silverman's rule-of-thumb bandwidth")
        mu, sd = float(np.mean(finite)), float(np.std(finite))
        xs = (finite - mu) / sd if standard and sd > 0 else finite
        xunit = "σ" if standard else unit
        fig = go.Figure()
        if plot_type in ("Histogram", "Both"):
            h = compute_pdf_robust(xs, bins)
            fig.add_trace(go.Bar(x=h.bin_centers, y=np.where(h.density > 0, h.density, np.nan), name='Histogram',
                                 marker_color='#1f77b4', opacity=0.55 if plot_type == "Both" else 0.85,
                                 width=(h.bin_centers[1] - h.bin_centers[0]) if len(h.bin_centers) > 1 else None))
        if plot_type != "Histogram":
            gx, gy, hw = kde_binned(xs, kernel, bw)
            fig.add_trace(go.Scatter(x=gx, y=np.where(gy > 0, gy, np.nan), mode='lines',
                                     name=f"Kernel density ({kernel}, h = {hw:.3g})",
                                     line=dict(color='#d62728', width=2.2)))
        if gauss:
            m0, s0 = (0.0, 1.0) if standard else (mu, sd)
            gx = np.linspace(xs.min(), xs.max(), 400)
            fig.add_trace(go.Scatter(x=gx, y=np.exp(-0.5 * ((gx - m0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi)),
                                     mode='lines', name='Gaussian', line=dict(color='black', width=1.5, dash='dash')))
        lab_style(fig, height=520, xtitle=f"{'(' + name + ' − mean) / σ' if standard else name}"
                  + (f" [{xunit}]" if xunit and not standard else ""), ytitle="Probability Density", logy=logy)
        if logy:
            # Lowest level the data support: one sample in one histogram bin
            h_floor = 1.0 / (len(xs) * (np.ptp(xs) / bins or 1.0))
            ys = [np.asarray(t.y, dtype=float) for t in fig.data if t.y is not None]
            top = max(np.nanmax(y) for y in ys)
            fig.update_yaxes(dtick=None, range=[np.log10(h_floor / 2), np.log10(top * 2)])
        fig.update_layout(bargap=0, hovermode='x unified')
        methods = (f"The probability density of {name}"
                   + (f", with increments δx(τ) = x(t + τ) − x(t) at τ = {lag * dt:.4g} s on a uniform grid,"
                      if quantity == "Increments" else "")
                   + f" was estimated from {_data_sentence(key, df, info)}"
                   + (f" with a histogram of {bins} bins" if plot_type != "Kernel Density" else "")
                   + (" and" if plot_type == "Both" else "")
                   + (f" with a {kernel} kernel density estimate (bandwidth {bw:g} × Silverman's rule)"
                      if plot_type != "Histogram" else "")
                   + (", standardised to zero mean and unit variance" if standard else "") + ".")
        _show(auto_legend(fig, width=760), "pdf", methods)
        if plot_type != "Histogram":
            st.caption("With many samples every kernel gives nearly the same curve; the kernel shape matters "
                       "for small samples and wide bandwidths. Change Bandwidth × to see the effect.")
    with right:
        with st.container(border=True):
            st.markdown("##### Statistical Summary")
            try:
                s = _ext_stats(np.ascontiguousarray(x), dt)
                extra = _turbulence_intensity(df, col, s) if quantity == "Values" else None
                st.markdown(_stats_html(s, unit, extra), unsafe_allow_html=True)
                st.caption(_STATS_NOTE + (_TI_NOTE if extra else ""))
            except Exception as e:
                st.error(f"Statistics: {e}")


# ============================================================================
# Structure functions and scale-dependent kurtosis
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _sf(values: np.ndarray, max_lag: int, n_lags: int):
    from physics import structure_functions, log_lags
    lags = log_lags(len(values), max_lag, n_lags)
    return lags, structure_functions(values, lags)


def render_sf_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import scaling_exponents
    from plots import lab_style, auto_legend, PLOTLY_CONFIG, RANGE_COLORS
    st.markdown("### Structure Functions and Scale-Dependent Kurtosis")
    lines = _lines(datasets)
    if not lines:
        st.info("Needs a time series dataset")
        return
    keys = list(lines)
    c1, c2, c3 = st.columns([2, 1, 1])
    key = c1.selectbox("Dataset", keys, key="sf_dataset") if len(keys) > 1 else keys[0]
    df = lines[key]
    comps = _components(df)
    opts = (["Vector"] if len(comps) >= 2 else []) + list(df.columns)
    if st.session_state.get("sf_col") not in opts:
        st.session_state["sf_col"] = opts[0]
    col = c2.selectbox("Variable", opts, key="sf_col",
                       format_func=lambda v: "Vector (all components)" if v == "Vector" else _col_name(v))
    dt = _cadence(df)
    n = len(df)
    max_s = c3.number_input("Largest Lag [s]", min_value=float(f"{10 * dt:.3g}"),
                            max_value=float(f"{n * dt / 2:.4g}"), value=float(f"{min(n * dt / 5, n * dt / 2):.3g}"),
                            format="%.4g", key=f"sf_max_{key}")
    cols = comps if col == "Vector" else [col]
    values = np.ascontiguousarray(_on_grid(df, cols)[1])
    with st.spinner("Computing increments at every lag"), _timed("Structure functions", st.session_state.get("perf_telemetry", False)):
        lags, sf = _sf(values, max(2, int(max_s / dt)), 40)
    tau = lags * dt
    unit = _unit_of(key, df)
    orders = [1, 2, 3, 4, 5, 6]
    p_max = max(1, int(np.floor(np.log10(n))) - 1)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for i, p in enumerate(orders):
            fig.add_trace(go.Scatter(x=tau, y=sf[f'S{p}'], mode='lines+markers', name=f"S<sub>{p}</sub>",
                                     line=dict(color=RANGE_COLORS[i % 5] if p != 6 else '#000', width=1.6),
                                     marker=dict(size=4), opacity=1 if p <= p_max else 0.45))
        unit_p = (unit if unit.isalpha() else f"({unit})") + "<sup>p</sup>"
        lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle=f"S<sub>p</sub>(τ) [{unit_p}]" if unit else "S<sub>p</sub>(τ)",
                  logx=True, logy=True, title="Structure Functions")
        sf_methods = (f"Structure functions S_p(τ) = ⟨|δx(τ)|^p⟩, p = 1–6, of the "
                      f"{'vector magnitude of the increments' if col == 'Vector' else 'increments of ' + _col_name(col)} "
                      f"were computed from {_data_sentence(key, df, info)} on a uniform {dt:.3g} s grid, skipping data "
                      f"gaps, at {len(lags)} logarithmically spaced lags from {tau[0]:.3g} to {tau[-1]:.3g} s. "
                      f"The scale-dependent kurtosis is K(τ) = ⟨δx_i⁴⟩/⟨δx_i²⟩²"
                      + (", averaged over the components." if col == 'Vector' else "."))
        _show(auto_legend(fig, width=600), "structure_functions", sf_methods)
    with right:
        fig = go.Figure()
        if col == "Vector" and sf['K_comp'].shape[1] > 1:
            for j, c in enumerate(cols):
                fig.add_trace(go.Scatter(x=tau, y=sf['K_comp'][:, j], mode='lines', name=str(c),
                                         line=dict(color=RANGE_COLORS[[3, 1, 2][j % 3]], width=1), opacity=0.6))
        fig.add_trace(go.Scatter(x=tau, y=sf['K'], mode='lines+markers', name='K (mean)' if col == "Vector" else 'K',
                                 line=dict(color='black', width=2.2), marker=dict(size=5)))
        fig.add_hline(y=3, line=dict(color='#888', dash='dash'), annotation_text="Gaussian",
                      annotation_position="bottom right")
        lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Kurtosis K(τ)", logx=True, logy=True,
                  title="Scale-Dependent Kurtosis")
        fig.update_yaxes(dtick=None)
        _show(auto_legend(fig, width=600), "kurtosis", sf_methods)

    st.markdown("#### Scaling Exponents ζ<sub>p</sub>", unsafe_allow_html=True)
    lo_d, hi_d = float(np.log10(tau[0])), float(np.log10(tau[-1]))
    f1, f2 = st.columns([3, 1])
    rng = f1.slider("Fit Range log₁₀ τ [s]", lo_d, hi_d, (lo_d + 0.2 * (hi_d - lo_d), lo_d + 0.7 * (hi_d - lo_d)),
                    step=0.05, key=f"sf_rng_{key}_{col}")
    ess = f2.checkbox("Extended Self-Similarity", key="sf_ess",
                      help="Fit S_p against S_3 instead of τ (Benzi et al. 1993); widens the usable range")
    zeta = scaling_exponents(tau, sf, orders, (10 ** rng[0], 10 ** rng[1]), ess=ess)
    pz = np.array(orders, dtype=float)
    zs = np.array([zeta[p][0] for p in orders])
    es = np.array([zeta[p][1] for p in orders])
    if not ess and np.isfinite(zeta[3][0]) and zeta[3][0] != 0:
        zs_n, es_n = zs / zeta[3][0], es / abs(zeta[3][0])
    else:
        zs_n, es_n = zs, es
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pz, y=zs_n, mode='markers+lines', name='Measured',
                                 error_y=dict(type='data', array=es_n, visible=True),
                                 line=dict(color='#d62728', width=2), marker=dict(size=8)))
        pp = np.linspace(0, 6.5, 50)
        fig.add_trace(go.Scatter(x=pp, y=pp / 3, mode='lines', name='K41: p/3', line=dict(color='#888', dash='dash')))
        sl = pp / 9 + 2 * (1 - (2 / 3) ** (pp / 3))
        fig.add_trace(go.Scatter(x=pp, y=sl, mode='lines', name='She–Lévêque', line=dict(color='#1f77b4', dash='dot')))
        lab_style(fig, height=380, xtitle="Order p", ytitle="ζ<sub>p</sub> / ζ<sub>3</sub>")
        fig.update_xaxes(range=[0, 6.5])
        _show(auto_legend(fig, width=700), "scaling_exponents",
              sf_methods + f" Scaling exponents ζ_p were fitted by least squares in log–log space over "
              f"τ = {10 ** rng[0]:.3g}–{10 ** rng[1]:.3g} s"
              + (" against S_3 (extended self-similarity; Benzi et al. 1993)" if ess else "")
              + " and normalised by ζ_3.")
    with g2:
        st.dataframe(pd.DataFrame({'p': orders,
                                   'ζ_p (fit)': [f"{z:.3f} ± {e:.3f}" for z, e in zip(zs, es)],
                                   'ζ_p / ζ_3': [f"{z:.3f}" for z in zs_n],
                                   'K41 p/3': [f"{p / 3:.3f}" for p in orders]}),
                     hide_index=True, width="stretch", height=35 * 7 + 3)
    st.caption(
        f"S_p(τ) = ⟨|δx(τ)|^p⟩ with δx the {'vector increment magnitude' if col == 'Vector' else 'increment'}. "
        f"K(τ) = ⟨δx_i⁴⟩/⟨δx_i²⟩², per component{' and averaged' if col == 'Vector' else ''}; "
        "Gaussian 3, and growth towards small τ is the signature of intermittency (e.g. Chasapis et al. 2017). "
        "ζ_p are normalised by ζ_3 so they compare with K41 (p/3) and She & Lévêque (1994). "
        f"With {n:,} samples, orders above about p = {p_max} are not converged (Dudok de Wit 2004) and drawn faded. "
        "Long series use every k-th increment, at most 2 million per lag.")


# ============================================================================
# Energy cascade rate (Politano–Pouquet third-order law)
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600)
def _cascade_inputs(probe: str, trange: tuple):
    """Ion moments (FPI DIS) with the magnetic field averaged onto their time stamps.

    Burst moments first for intervals up to 3 h, fast survey otherwise. Returns arrays on
    the FPI time stamps: t (ns), v (km/s, GSE), b (nT, GSE), n (cm⁻³), and the median T_i (eV).
    """
    from datetime import datetime
    from downloader import load_mms_universal, load_products
    fmt = '%Y-%m-%d %H:%M:%S'
    dur = (datetime.strptime(trange[1], fmt) - datetime.strptime(trange[0], fmt)).total_seconds()
    errors = []
    for rate in (('brst', 'fast') if dur <= 3 * 3600 else ('fast', 'brst')):
        try:
            v = load_products(resolve('fpi', probe, rate, 'dis-moms', 'Bulk velocity', '', 'gse'), list(trange))['DIS']
            n = load_products(resolve('fpi', probe, rate, 'dis-moms', 'Number density'), list(trange))['DIS']
            t = load_products(resolve('fpi', probe, rate, 'dis-moms', 'Temperature'), list(trange))['DIS']
            fgm = load_mms_universal(instrument='fgm', trange=list(trange), probe=probe,
                                     data_rate='brst' if rate == 'brst' else 'srvy', level='l2', coord='gse')['FGM']
        except Exception as e:
            errors.append(f"{rate}: {e}")
            continue
        if len(v) < 50:
            errors.append(f"{rate}: only {len(v)} samples")
            continue
        tf = v.index.values.astype('datetime64[ns]').astype('int64')
        dens = n['N'].reindex(v.index, method='nearest').to_numpy(dtype=float)
        # Field averaged over each FPI sampling interval (boxcar between mid-points)
        edges = np.concatenate([[tf[0] - (tf[1] - tf[0]) / 2], (tf[1:] + tf[:-1]) / 2,
                                [tf[-1] + (tf[-1] - tf[-2]) / 2]])
        tb = fgm.index.values.astype('datetime64[ns]').astype('int64')
        slot = np.searchsorted(edges, tb) - 1
        ok = (slot >= 0) & (slot < len(tf))
        bvals = fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float)
        ok &= np.all(np.isfinite(bvals), axis=1)
        cnt = np.bincount(slot[ok], minlength=len(tf)).astype(float)
        b = np.column_stack([np.bincount(slot[ok], weights=bvals[ok, j], minlength=len(tf)) for j in range(3)])
        with np.errstate(invalid='ignore', divide='ignore'):
            b /= cnt[:, None]
        t_i = float(np.nanmedian((t['T_par'] + 2 * t['T_perp']) / 3))
        return dict(t=tf, v=v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), b=b, n=dens, t_i=t_i, rate=rate,
                    source=f"FPI DIS {'burst' if rate == 'brst' else 'fast survey'} moments and FGM "
                           f"{'burst' if rate == 'brst' else 'survey'}, field averaged over each FPI sample")
    raise ValueError("no FPI ion moments for this interval (" + "; ".join(errors) + ")")


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _cascade(v: np.ndarray, b_a: np.ndarray, dt: float, max_lag: int):
    from physics import cascade_rate, log_lags
    lags = log_lags(len(v), max_lag, 30)
    return lags, cascade_rate(v, b_a, lags, dt)


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _sci(x: float, digits: int = 3) -> str:
    """5.45e+07 -> '5.45 × 10⁷'; plain numbers between 0.01 and 10⁴ stay plain."""
    if not np.isfinite(x):
        return "–"
    if x == 0 or 1e-2 <= abs(x) < 1e4:
        return f"{x:.{digits}g}"
    m, e = f"{x:.{digits - 1}e}".split('e')
    return f"{m} × 10{str(int(e)).translate(_SUP)}"


def render_cascade_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import alfven_units, correlation_time, angle_deg, _E, _MP
    from plots import lab_style, auto_legend
    st.markdown("### Energy Cascade Rate")
    probe, trange = _plasma_probe(info), info.get('trange')
    if not probe or not trange or not trange[0]:
        st.info("Needs an MMS interval loaded from the SDC: the rate is computed from the FPI ion "
                "moments and FGM field of that spacecraft.")
        return
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('cascade_inputs', {})
    if key not in store:
        st.markdown(f"<p class='lede'>The third-order law of Politano and Pouquet (1998) gives the rate at which "
                    f"energy flows through the inertial range. It needs the ion velocity and density with the "
                    f"magnetic field, so this downloads the FPI ion moments and FGM data of MMS{probe} for the "
                    f"loaded interval.</p>", unsafe_allow_html=True)
        if st.button("Compute Cascade Rate", type="primary", key="cascade_go"):
            try:
                with st.spinner("Loading FPI ion moments and FGM"):
                    store[key] = _cascade_inputs(probe, tuple(trange))
                st.rerun()
            except Exception as e:
                st.error(str(e))
        return
    inp = store[key]
    df = pd.DataFrame(np.column_stack([inp['v'], inp['b'], inp['n']]),
                      index=pd.to_datetime(inp['t']), columns=['vx', 'vy', 'vz', 'bx', 'by', 'bz', 'n'])
    _, grid, dt = _on_grid(df, list(df.columns))
    v, bnt, dens = grid[:, :3], grid[:, 3:6], grid[:, 6]
    n0 = float(np.nanmean(dens))
    b_a = alfven_units(bnt, n0)
    nsamp = int(np.isfinite(v[:, 0]).sum())
    dur = nsamp * dt

    c1, c2 = st.columns([1, 2])
    max_s = c1.number_input("Largest Lag [s]", min_value=float(f"{10 * dt:.3g}"),
                            max_value=float(f"{len(v) * dt / 2:.4g}"),
                            value=float(f"{len(v) * dt / 4:.3g}"), format="%.4g", key=f"cas_max_{key}")
    lags, res = _cascade(np.ascontiguousarray(v), np.ascontiguousarray(b_a), dt, max(2, int(max_s / dt)))
    tau = lags * dt
    speed = res['speed']

    # Inertial range: from the ion scale (larger of ρ_i and d_i, Taylor-shifted) to the correlation time
    b0 = float(np.linalg.norm(np.nanmean(bnt, axis=0)))
    d_i = 227.7 / np.sqrt(n0)                                               # km
    rho_i = np.sqrt(2 * inp['t_i'] * _E / _MP) / (_E * b0 * 1e-9 / _MP) / 1e3   # km
    tau_i = max(d_i, rho_i) / speed
    tau_c = correlation_time(bnt, dt)
    ok_rng = np.isfinite(tau_c) and tau_c > tau_i
    lo_d, hi_d = float(np.log10(tau[0])), float(np.log10(tau[-1]))
    if ok_rng:
        dflt = (float(np.clip(np.log10(tau_i), lo_d, hi_d)), float(np.clip(np.log10(tau_c), lo_d, hi_d)))
    else:
        dflt = (lo_d + 0.3 * (hi_d - lo_d), lo_d + 0.7 * (hi_d - lo_d))
    if dflt[1] - dflt[0] < 0.1:
        dflt = (lo_d + 0.3 * (hi_d - lo_d), lo_d + 0.7 * (hi_d - lo_d))
    rng = c2.slider("Average Over log₁₀ τ [s]", lo_d, hi_d, dflt, step=0.05, key=f"cas_rng_{key}",
                    help="Defaults to the inertial range, from the ion scale to the correlation time")
    sel = (tau >= 10 ** rng[0]) & (tau <= 10 ** rng[1]) & np.isfinite(res['eps'])

    fig = go.Figure()
    if ok_rng:
        fig.add_vrect(x0=tau_i, x1=tau_c, fillcolor="rgba(53,102,214,0.07)", line_width=0, layer='below')
    for name, k, color, width in (("ε<sup>+</sup>", 'eps_p', '#d62728', 1.2), ("ε<sup>−</sup>", 'eps_m', '#1f77b4', 1.2),
                                  ("ε", 'eps', 'black', 2.0)):
        y = res[k]
        fig.add_trace(go.Scatter(x=tau, y=np.abs(y), mode='lines', name=name, line=dict(color=color, width=width),
                                 opacity=1 if k == 'eps' else 0.7))
        pos = y > 0
        fig.add_trace(go.Scatter(x=tau[pos], y=y[pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5, symbol='circle'),
                                 error_y=dict(type='data', array=res['err'][pos], visible=True, thickness=1, color='#999')
                                 if k == 'eps' else None))
        fig.add_trace(go.Scatter(x=tau[~pos], y=-y[~pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5, symbol='circle-open',
                                             line=dict(width=1.2))))
    for t_, lbl in ((tau_i, "ion scale"), (tau_c, "τ<sub>c</sub>")):
        if np.isfinite(t_) and tau[0] <= t_ <= tau[-1]:
            fig.add_vline(x=t_, line=dict(color='#888', dash='dot', width=1))
            # Annotations on a log axis take log10 of the position
            fig.add_annotation(x=np.log10(t_), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="|ε| [J kg<sup>−1</sup> s<sup>−1</sup>]",
              logx=True, logy=True, title=f"MMS{probe} Energy Cascade Rate")
    methods = (
            f"The energy cascade rate was estimated from the third-order law of Politano and Pouquet (1998) using "
            f"MMS{probe} {inp['source']}, {_period(df)}. With the Elsasser fields z± = v ± b, b = B/√(μ₀ρ) with "
            f"the mean density n = {n0:.3g} cm⁻³, and Taylor's hypothesis along the mean flow U = {speed:.0f} km/s, "
            f"ε± = 3⟨(δz∓·Û)|δz±|²⟩/(4Uτ) and ε = (ε⁺ + ε⁻)/2 at {len(lags)} logarithmically spaced lags from "
            f"{tau[0]:.3g} s to {tau[-1]:.3g} s. Increments were taken on a uniform {dt:.3g} s grid and skip data "
            f"gaps. ε was averaged over τ = {10 ** rng[0]:.3g}–{10 ** rng[1]:.3g} s"
            + (f", between the ion scale ({tau_i:.3g} s) and the correlation time ({tau_c:.3g} s)." if ok_rng else "."))
    _show(auto_legend(fig, width=900), "cascade_rate", methods)
    eps_sel = res['eps'][sel]
    rho = n0 * 1e6 * _MP
    left, right = st.columns(2, gap="large")
    with left:
        if len(eps_sel):
            m, sd = float(np.mean(eps_sel)), float(np.std(eps_sel))
            frac = float(np.mean(eps_sel > 0))
            rows = [("ε, mean over the range", f"({_sci(m)}) ± {_sci(sd, 2)} J kg⁻¹ s⁻¹"),
                    ("ε⁺, ε⁻", f"{_sci(float(np.mean(res['eps_p'][sel])))}, "
                               f"{_sci(float(np.mean(res['eps_m'][sel])))} J kg⁻¹ s⁻¹"),
                    ("ρε", f"{_sci(m * rho)} W m⁻³"),
                    ("Lags with ε > 0", f"{frac * 100:.0f} % of {int(sel.sum())}")]
        else:
            rows = [("ε", "no lags in the chosen range")]
        n_corr = dur / tau_c if np.isfinite(tau_c) else float('nan')
        rows += [("Mean flow U", f"{speed:.0f} km/s"),
                 ("θ<sub>BV</sub>", f"{angle_deg(np.nanmean(bnt, axis=0), np.nanmean(v, axis=0)):.0f}°"),
                 ("n, |B₀|", f"{n0:.3g} cm⁻³, {b0:.3g} nT"),
                 ("Ion scale, τ<sub>c</sub>", f"{tau_i:.3g} s, {tau_c:.3g} s" if np.isfinite(tau_c) else f"{tau_i:.3g} s, –"),
                 ("Correlation times in the interval", f"{n_corr:.0f}" if np.isfinite(n_corr) else "–"),
                 ("Samples", f"{nsamp:,} at {dt:.3g} s")]
        st.markdown(_table_html(rows), unsafe_allow_html=True)
    right.caption(
        "Filled markers: ε > 0, a direct cascade towards small scales. Open markers: ε < 0. Error bars on ε are "
        "standard errors counting one independent sample per lag length. The shaded band is the inertial range, "
        "from the Taylor-shifted ion scale (the larger of ρ_i and d_i) to the correlation time of B. The law assumes "
        "homogeneous, isotropic, incompressible turbulence and Taylor's hypothesis; in the magnetosheath, "
        "compressible corrections can change ε by a factor of a few (Andrés et al. 2019; Hadid et al. 2018). "
        "Typical values: 10²–10⁴ J kg⁻¹ s⁻¹ in the solar wind at 1 au, 10⁵–10⁸ in the magnetosheath "
        "(Bandyopadhyay et al. 2018).")
    if np.isfinite(n_corr) and n_corr < 10:
        st.warning(f"The interval spans only about {n_corr:.0f} correlation times. Third-order moments converge "
                   "slowly (Podesta et al. 2009; Hadid et al. 2018): treat ε as an order of magnitude.")
    if not ok_rng:
        st.caption("The correlation time is not longer than the ion scale here, so no inertial range is marked.")


# ============================================================================
# Partial variance of increments
# ============================================================================

def render_pvi_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import pvi_series, pvi_events, structure_functions
    from plots import lab_style, PLOTLY_CONFIG
    st.markdown("### Partial Variance of Increments (PVI)")
    st.markdown(r"""
For a vector field $\mathbf{B}$ sampled at times $t$, with lag $\tau$ (Greco et al. 2008, 2018):

$$\mathrm{PVI}(t,\tau) = \frac{|\Delta\mathbf{B}(t,\tau)|}{\sqrt{\langle|\Delta\mathbf{B}(t,\tau)|^2\rangle}}, \qquad \Delta\mathbf{B}(t,\tau) = \mathbf{B}(t+\tau) - \mathbf{B}(t)$$

The angle brackets average over the whole interval or over a moving window that spans many correlation times.
PVI > 3 marks non-Gaussian structures, PVI > 6 is typical of current sheets and reconnection sites (Servidio et al. 2011),
and PVI > 8 of the most intense ones. Each value is placed at the centre of its increment, $t + \tau/2$.
""")
    vec = {k: v for k, v in _lines(datasets).items() if len(_components(v)) == 3}
    if not vec:
        st.info("PVI needs a vector dataset (three components)")
        return
    keys = list(vec)
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    key = c1.selectbox("Dataset", keys, key="pvi_dataset") if len(keys) > 1 else keys[0]
    df = vec[key]
    dt = _cadence(df)
    comps = _components(df)
    max_lag = max(2, min(len(df) // 10, int(round(10.0 / dt)) if dt > 0 else 100))
    lag = c2.number_input("Lag τ (samples)", 1, max_lag, 1, key="pvi_lag")
    threshold = c3.number_input("Threshold θ", 0.5, 20.0, 3.0, 0.5, key="pvi_theta")
    avg = c4.selectbox("Average Over", ["Whole Interval", "Moving Window"], key="pvi_avg")
    window = None
    if avg == "Moving Window":
        win_s = st.number_input("Window [s]", min_value=float(f"{50 * dt:.3g}"),
                                value=float(f"{max(50 * dt, len(df) * dt / 10):.3g}"), format="%.4g",
                                key="pvi_win", help="Should span many correlation times (Greco et al. 2018)")
        window = int(win_s / dt)
    grid_t, vals, dt = _on_grid(df, comps)
    with _timed("PVI compute", st.session_state.get("perf_telemetry", False)):
        pvi, rms = pvi_series(vals, int(lag), window)
    if not len(pvi):
        st.error("Not enough data for this lag")
        return
    t_mid = grid_t[:-lag] + pd.Timedelta(seconds=lag * dt / 2)
    events, n_events = pvi_events(pvi, t_mid.values, threshold, dt)
    unit = _unit_of(key, df)
    label = df.attrs.get('label', 'B')

    plot = _subsample_df(pd.DataFrame({'pvi': pvi}, index=t_mid), subsample_pts)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=plot.index, y=plot['pvi'].to_numpy(), mode='lines', name='PVI',
                               line=dict(color='black', width=1.1), hovertemplate='PVI %{y:.2f}<extra></extra>'))
    for th, c in ((threshold, '#d62728'),) + (((6.0, '#ff7f0e'),) if threshold < 6 else ()):
        fig.add_hline(y=th, line=dict(color=c, dash='dash', width=1.2), annotation_text=f"{th:g}",
                      annotation_position="top left", annotation_font=dict(color=c))
    probe = _probe_of(df, info)
    coord = (df.attrs.get('coord') or '').upper()
    lab_style(fig, height=430, xtitle="Epoch [UTC]", ytitle=f"PVI ({label}, τ = {lag * dt:.3g} s)",
              title=_interval_title(probe, f"PVI of {label}", coord, df.index))
    fig.update_layout(showlegend=False, hovermode='x')
    methods = (f"The partial variance of increments, PVI = |ΔB(t, τ)|/√⟨|ΔB|²⟩ (Greco et al. 2008), was computed from "
               f"{_data_sentence(key, df, info)} on a uniform {dt:.3g} s grid at τ = {lag * dt:.3g} s ({lag} "
               f"sample{'s' if lag != 1 else ''}), with the average taken "
               + (f"over a moving window of {window * dt:.3g} s" if window else "over the whole interval")
               + f". Events are contiguous runs above θ = {threshold:g}.")
    _show(fig, "pvi", methods)

    flat = structure_functions(vals, np.array([int(lag)]), orders=(2,))['K'][0]
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(_table_html([
        ("Maximum PVI", f"{np.nanmax(pvi):.2f}"),
        (f"Events above θ = {threshold:g}", f"{n_events:,}"),
        (f"Time above θ = {threshold:g}", f"{100 * np.mean(pvi > threshold):.2f} %"),
        ("Increment flatness K(τ)", f"{flat:.2f}"),
        ("RMS increment", f"{rms:.3g} {unit}"),
        ("Lag τ", f"{lag} sample{'s' if lag != 1 else ''}, {lag * dt:.4g} s")]), unsafe_allow_html=True)
    c2.caption("An event is a run of consecutive samples above the threshold. For Gaussian vector increments "
               "PVI² follows χ²₃/3, so PVI > 3 would occur in only about 0.0006 % of samples. "
               "K(τ) = ⟨ΔB_i⁴⟩ / ⟨ΔB_i²⟩², averaged over the components, is 3 for Gaussian increments. "
               f"{_dataset_line(key, df, info)}")
    if events:
        st.markdown("#### Strongest Events")
        st.dataframe(pd.DataFrame({
            'Peak Time (UTC)': pd.to_datetime([e['time'] for e in events]).strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3],
            'Peak PVI': [f"{e['peak']:.2f}" for e in events],
            'Duration Above θ [s]': [f"{e['duration']:.3g}" for e in events]}),
            hide_index=True, width="stretch", height=min(36 * (len(events) + 1) + 4, 330))


# ============================================================================
# Interval summary
# ============================================================================

def render_summary_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from physics import data_quality, correlation_time
    st.markdown("### Interval Summary")
    st.caption("Data quality and the numbers that describe this interval as a turbulence sample, "
               "for every loaded dataset.")
    valid = _valid(datasets)

    st.markdown("#### Data Coverage")
    rows = []
    for k, df in valid.items():
        q = data_quality(df.index.values)
        nan = float(np.mean(~np.isfinite(df.to_numpy(dtype=np.float64)))) if df.size else 0.0
        rows.append({'Dataset': k, 'Samples': f"{len(df):,}",
                     'Cadence': f"{q['dt']:.4g} s" if q['dt'] >= 0.01 else f"{1 / q['dt']:.4g} /s",
                     'Duration': _duration_text(df.index[0], df.index[-1]) or f"{q['duration']:.3g} s",
                     'Coverage': f"{100 * q['coverage']:.1f} %", 'Gaps': q['gaps'],
                     'Longest Gap': f"{q.get('longest_gap', 0):.3g} s", 'Missing Values': f"{100 * nan:.2f} %"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("A gap is a step longer than 1.5 times the median cadence. Coverage is the fraction of the "
               "interval with data.")

    vectors = {k: df for k, df in _lines(valid).items() if len(_components(df)) == 3}
    if vectors:
        st.markdown("#### Fluctuations of Vector Fields")
        rows = []
        for k, df in vectors.items():
            comps = _components(df)
            v = df[comps].to_numpy(dtype=np.float64)
            v = v[np.all(np.isfinite(v), axis=1)]
            if len(v) < 10:
                continue
            dt = _cadence(df)
            mean = v.mean(axis=0)
            b0 = float(np.linalg.norm(mean))
            cov = np.cov(v.T)
            db = float(np.sqrt(np.trace(cov)))
            eig, vecs = np.linalg.eigh(cov)
            kmin = vecs[:, 0]
            ang = float(np.degrees(np.arccos(abs(kmin @ mean) / (b0 or 1))))
            tau_c = correlation_time(v, dt)
            half = len(v) // 2
            drift = float(np.linalg.norm(v[:half].mean(axis=0) - v[half:].mean(axis=0)) / db) if db else float('nan')
            unit = _unit_of(k, df)
            rows.append({'Dataset': k, 'Mean |⟨V⟩|': f"{b0:.4g} {unit}", 'δ RMS': f"{db:.4g} {unit}",
                         'δ / |⟨V⟩|': f"{db / b0:.3g}" if b0 else "n/a",
                         'Variance Ratios λ₁/λ₂, λ₂/λ₃': f"{eig[2] / eig[1]:.2g}, {eig[1] / eig[0]:.2g}",
                         'Min. Variance vs Mean': f"{ang:.0f}°",
                         'τ_c': f"{tau_c:.3g} s" if np.isfinite(tau_c) else "> interval",
                         'T / τ_c': f"{len(v) * dt / tau_c:.0f}" if np.isfinite(tau_c) else "< 1",
                         'Mean Drift / δ': f"{drift:.2f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("δ RMS = √(trace of the covariance); δ/|⟨V⟩| near or above 1 means fluctuations as large as "
                   "the mean field. Variance ratios are from the covariance eigenvalues λ₁ ≥ λ₂ ≥ λ₃ (minimum "
                   "variance analysis); the angle is between the minimum-variance direction and the mean. "
                   "τ_c: correlation time of the trace (autocorrelation 1/e). T/τ_c counts independent samples: "
                   "statistics converge when it is large (tens or more). Mean drift / δ compares the means of "
                   "the two halves; above about 0.5 the interval is not stationary.")

    st.markdown("#### Variables")
    rows = []
    for k, df in _lines(valid).items():
        dt = _cadence(df)
        for c in df.columns:
            x = df[c].to_numpy(dtype=np.float64)
            f = x[np.isfinite(x)]
            if len(f) < 4:
                continue
            from scipy import stats as _st
            m, s = float(f.mean()), float(f.std(ddof=1))
            name = f"|{df.attrs.get('label', '')}|" if str(c).lower() in ('bt', 'vt', 'et') else str(c)
            rows.append({'Dataset': k, 'Variable': name, 'Unit': _unit_of(k, df), 'Mean': f"{m:.4g}",
                         'σ': f"{s:.4g}", 'Min': f"{f.min():.4g}", 'Max': f"{f.max():.4g}",
                         'Skewness': f"{_st.skew(f):.2f}", 'Flatness': f"{_st.kurtosis(f, fisher=False):.2f}",
                         'τ_c [s]': f"{correlation_time(x, dt):.3g}"})
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download Summary (CSV)", table.to_csv(index=False), "mms_interval_summary.csv",
                           "text/csv")
    specs = {k: df for k, df in valid.items() if df.attrs.get('kind') == 'spectrogram'}
    if specs:
        st.markdown("#### Energy Spectrograms")
        st.dataframe(pd.DataFrame([{
            'Dataset': k, 'Spectra': f"{len(df):,}", 'Channels': df.shape[1],
            'Energy Range': f"{np.nanmin(df.attrs.get('energies') or [np.nan]):.3g} – "
                            f"{np.nanmax(df.attrs.get('energies') or [np.nan]):.3g} {df.attrs.get('energy_unit', '')}",
            'Cadence': f"{_cadence(df):.3g} s", 'Unit': df.attrs.get('unit', '')} for k, df in specs.items()]),
            hide_index=True, width="stretch")


# ============================================================================
# Event overview: the standard MMS multi-panel plot
# ============================================================================

_OVERVIEW_PANELS = ["Magnetic Field B", "Electric Field E", "Density", "Ion Velocity", "Electron Velocity",
                    "Temperature", "Ion Spectrogram", "Electron Spectrogram"]
_OVERVIEW_DEFAULT = ["Magnetic Field B", "Density", "Ion Velocity", "Ion Spectrogram", "Electron Spectrogram"]


def _overview_loader(name: str, probe: str, burst: bool, tr: list):
    from downloader import load_mms_universal, load_products
    fr = 'brst' if burst else 'fast'
    if name == "Magnetic Field B":
        return load_mms_universal(instrument='fgm', trange=tr, probe=probe, data_rate='brst' if burst else 'srvy',
                                  level='l2', coord='gse')['FGM']
    if name == "Electric Field E":
        return load_products(resolve('edp', probe, fr, 'dce', 'E', '', 'gse'), tr)['EDP']
    if name == "Density":
        return load_products(resolve('fpi', probe, fr, '', 'Number density'), tr)
    if name == "Ion Velocity":
        return load_products(resolve('fpi', probe, fr, 'dis-moms', 'Bulk velocity', '', 'gse'), tr)['DIS']
    if name == "Electron Velocity":
        return load_products(resolve('fpi', probe, fr, 'des-moms', 'Bulk velocity', '', 'gse'), tr)['DES']
    if name == "Temperature":
        return load_products(resolve('fpi', probe, fr, '', 'Temperature'), tr)
    if name == "Ion Spectrogram":
        return load_products(resolve('fpi', probe, fr, 'dis-moms', 'Energy spectrogram'), tr)['DIS']
    if name == "Electron Spectrogram":
        return load_products(resolve('fpi', probe, fr, 'des-moms', 'Energy spectrogram'), tr)['DES']
    raise ValueError(name)


def _overview_data(probe: str, burst: bool, trange: tuple, panels: tuple):
    """Each panel is loaded once per (spacecraft, resolution, interval) and kept in the session,
    so adding a panel loads only that panel."""
    store = st.session_state.setdefault('overview_cache', {})
    if store.get('_key') != (probe, burst, trange):
        store.clear()
        store['_key'] = (probe, burst, trange)
    out, errors = {}, []
    for name in panels:
        if name not in store:
            try:
                store[name] = ('ok', _overview_loader(name, probe, burst, list(trange)))
            except Exception as e:
                store[name] = ('error', str(e))
        status, value = store[name]
        if status == 'ok':
            out[name] = value
        else:
            errors.append(f"{name}: {value}")
    return out, errors


def render_overview(datasets: dict, info: dict, subsample_pts: int):
    from plots import plot_stack, PLOTLY_CONFIG, COMPONENT_COLORS
    st.markdown("### Event Overview")
    trange = info.get('trange')
    if not trange or not trange[0]:
        st.info("The overview needs an interval loaded from the SDC.")
        return
    probes = info.get('probes') or [info.get('probe', '1')]
    c1, c2 = st.columns([1, 1])
    probe = c1.selectbox("Spacecraft", ["1", "2", "3", "4"], index="1234".index(str(probes[0])) if str(probes[0]) in "1234" else 0,
                         key="ov_probe", format_func=lambda p: f"MMS{p}")
    from datetime import datetime
    fmt = '%Y-%m-%d %H:%M:%S'
    minutes = (datetime.strptime(trange[1], fmt) - datetime.strptime(trange[0], fmt)).total_seconds() / 60
    res = c2.segmented_control("Resolution", ["Survey", "Burst"], default="Burst" if minutes <= 15 else "Survey",
                               key="ov_res",
                               help="Burst: FGM 128/s, FPI 0.15 s (ions) and 0.03 s (electrons), only in burst "
                                    "intervals. Survey: FGM 16/s, FPI 4.5 s.") or "Survey"
    panels = st.pills("Panels", _OVERVIEW_PANELS, selection_mode="multi", default=_OVERVIEW_DEFAULT, key="ov_panels")
    if not panels:
        st.caption("Pick at least one panel")
        return
    burst = res == "Burst"
    if minutes > 120 and burst:
        st.warning("Burst data over more than two hours means many large files; Survey is faster.")
    with st.spinner("Loading the overview panels"), _timed("Overview", st.session_state.get("perf_telemetry", False)):
        data, errors = _overview_data(probe, burst, tuple(trange), tuple(p for p in _OVERVIEW_PANELS if p in panels))
    budget = max(3000, subsample_pts // 4)
    out = []

    def line(name, df, cols, colors, ytitle, log=False):
        sub = _subsample_df(df[cols], budget)
        out.append({'kind': 'lines', 'log': log, 'ytitle': ytitle,
                    'traces': [(n, sub.index, sub[c].to_numpy(), col) for c, n, col in zip(cols, cols, colors)]})
    for name in _OVERVIEW_PANELS:
        if name not in panels or name not in data:
            continue
        d = data[name]
        if name == "Magnetic Field B":
            line(name, d, ['Bx', 'By', 'Bz', 'Bt'], COMPONENT_COLORS[:3] + ['#000000'], "B GSE<br>[nT]")
            out[-1]['traces'][-1] = ('|B|',) + out[-1]['traces'][-1][1:]
        elif name == "Electric Field E":
            line(name, d, ['Ex', 'Ey', 'Ez'], COMPONENT_COLORS[:3], "E GSE<br>[mV/m]")
        elif name in ("Ion Velocity", "Electron Velocity"):
            s = 'i' if name.startswith('Ion') else 'e'
            line(name, d, ['Vx', 'Vy', 'Vz'], COMPONENT_COLORS[:3], f"V<sub>{s}</sub> GSE<br>[km/s]")
            out[-1]['traces'] = [(f"V{s}{n[-1]}",) + t[1:] for n, t in zip(['Vx', 'Vy', 'Vz'], out[-1]['traces'])]
        elif name == "Density":
            traces = []
            for sp, lbl, col in (('DIS', 'N<sub>i</sub>', '#000000'), ('DES', 'N<sub>e</sub>', '#d62728')):
                if sp in d:
                    sub = _subsample_df(d[sp][['N']], budget)
                    traces.append((lbl, sub.index, sub['N'].to_numpy(), col))
            out.append({'kind': 'lines', 'traces': traces, 'ytitle': "N<br>[cm⁻³]", 'log': True})
        elif name == "Temperature":
            traces = []
            for sp, lbl, col in (('DIS', 'T<sub>i</sub>', '#000000'), ('DES', 'T<sub>e</sub>', '#d62728')):
                if sp in d:
                    tt = (d[sp]['T_par'] + 2 * d[sp]['T_perp']) / 3
                    sub = _subsample_df(tt.to_frame('T'), budget)
                    traces.append((lbl, sub.index, sub['T'].to_numpy(), col))
            out.append({'kind': 'lines', 'traces': traces, 'ytitle': "T<br>[eV]", 'log': True})
        else:
            s = 'Ion' if name.startswith('Ion') else 'Electron'
            out.append(_spectrogram_panel(name, d, f"{s} E<br>[eV]"))
    for e in errors:
        st.warning(f"Not loaded: {e}")
    if not out:
        return
    title = _interval_title(probe, "Overview", '', next(iter(data.values())).index
                            if not isinstance(next(iter(data.values())), dict) else
                            next(iter(next(iter(data.values())).values())).index)
    fig = plot_stack(out, title=title)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    st.caption(f"MMS{probe}, FGM {'burst' if burst else 'survey'} and FPI {'burst' if burst else 'fast survey'} "
               "moments and omnidirectional energy spectra (differential energy flux, keV/(cm² s sr keV)), "
               "GSE. Panels share the time axis. These products are loaded for the overview only; "
               "load them from the data form to analyse them.")


# ============================================================================
# Pages and entry point
# ============================================================================

_FORM_KEYS = {"inst_key", "probe", "fpi_species", "start_date", "end_date", "start_time", "end_time",
              "start_mode", "plot_res", "perf_telemetry", "example_event"}
_FORM_PREFIXES = ("rate_", "dt_", "q_", "sp_", "c_")


def _analysis_page(fn, needs_trange: bool = False):
    """Wrap an analysis view: show it on the loaded data, or point to the data form."""
    def run():
        data = st.session_state.get('data') or {}
        info = st.session_state.get('download_info', {})
        if not st.session_state.get('data_loaded') or not data:
            st.markdown(f"### {PAGE_TITLES[fn.__name__]}")
            st.info("No data loaded yet. Choose an instrument and an interval first.")
            if st.button("Go to Load Data", type="primary"):
                _go('load')
            return
        fn(data, info, st.session_state.get('subsample_pts', 50_000))
    run.__name__ = f"page_{fn.__name__}"
    return run


PAGE_TITLES = {
    'render_overview': "Event Overview",
    'render_time_series_analysis': "Time Series",
    'render_summary_analysis': "Interval Summary",
    'render_plasma_page': "Plasma Parameters",
    'render_context_page': "Solar Wind and Region",
    'render_psd_analysis': "Power Spectral Density (PSD)",
    'render_wavelet_analysis': "Wavelet Spectrogram",
    'render_pdf_analysis': "PDF and Moments",
    'render_sf_analysis': "Structure Functions",
    'render_cascade_analysis': "Energy Cascade Rate",
    'render_pvi_analysis': "Partial Variance of Increments (PVI)",
}


def main():
    apply_custom_css()
    for k, v in (('data', None), ('data_loaded', False), ('download_info', {}), ('upload_info', {})):
        if k not in st.session_state:
            st.session_state[k] = v
    # Keep the form choices while another page is shown: Streamlit drops the state of
    # widgets that are not drawn, and the data form should come back as it was left.
    for k in list(st.session_state.keys()):
        if k in _FORM_KEYS or k.startswith(_FORM_PREFIXES):
            st.session_state[k] = st.session_state[k]

    def page(key, fn, path):
        p = st.Page(_analysis_page(fn), title=PAGE_TITLES[fn.__name__], url_path=path)
        PAGES[key] = p
        return p
    PAGES['load'] = st.Page(render_data_loader, title="Load Data", url_path="load", default=True)
    nav = st.navigation({
        "Data": [PAGES['load']],
        "Inspect": [page('overview', render_overview, 'overview'),
                    page('ts', render_time_series_analysis, 'time-series'),
                    page('summary', render_summary_analysis, 'summary'),
                    page('context', render_context_page, 'solar-wind')],
        "Plasma": [page('plasma', render_plasma_page, 'plasma')],
        "Spectra": [page('psd', render_psd_analysis, 'psd'),
                    page('wavelet', render_wavelet_analysis, 'wavelet')],
        "Statistics": [page('pdf', render_pdf_analysis, 'pdf'),
                       page('sf', render_sf_analysis, 'structure-functions'),
                       page('cascade', render_cascade_analysis, 'cascade-rate'),
                       page('pvi', render_pvi_analysis, 'pvi')],
    }, position="sidebar", expanded=True)
    _open_link()
    _sync_link()
    # Logo for the top-left corner while the sidebar is collapsed (hidden otherwise, see styles.py)
    if st.button("MMS Turbulence Laboratory, home", key="main_logo"):
        _go('load')
    if err := st.session_state.pop('link_error', None):
        st.error(err)
    render_sidebar()
    nav.run()


if __name__ == "__main__":
    main()
