"""
downloader.py - MMS data download module
========================================
Download MMS mission data from NASA CDAWeb or the LASP MMS Science Data Center.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import List, Optional
import warnings
import tempfile
import os
import streamlit as st
import zipfile
from typing import Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import hashlib
import json
import pickle
from pathlib import Path
import threading
import time
import re

# ============================================================================
# Server-Side Caching Configuration
# ============================================================================

# Cache directory for downloaded data
CACHE_DIR = Path(os.environ.get('MMS_CACHE_DIR', '.cache/mms_data'))
CACHE_MAX_AGE_DAYS = int(os.environ.get('MMS_CACHE_MAX_AGE_DAYS', '30'))  # Keep files for 30 days
CACHE_MAX_SIZE_MB = int(os.environ.get('MMS_CACHE_MAX_SIZE_MB', '5000'))  # Max 5GB cache
MAX_DOWNLOAD_WORKERS = int(os.environ.get('MMS_MAX_DOWNLOAD_WORKERS', '4'))

_thread_local = threading.local()


@st.cache_resource(show_spinner=False)
def _get_cdas_client():
    """Create and cache a CDAWeb client (resource)."""
    from cdasws import CdasWs
    return CdasWs(timeout=(10, 120))


def _get_requests_session() -> requests.Session:
    """
    Get a thread-local requests Session with connection pooling + retries.

    Using a session enables keep-alive reuse across downloads, improving throughput.
    """
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        pool_size = max(4, MAX_DOWNLOAD_WORKERS * 2)
        adapter = HTTPAdapter(max_retries=retries, pool_connections=pool_size, pool_maxsize=pool_size)
        session.mount('https://', adapter)
        session.mount('http://', adapter)
        _thread_local.session = session
    return session

def _ensure_cache_dir():
    """Create cache directory if it doesn't exist."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR

def _generate_cache_key(params: Dict[str, Any]) -> str:
    """Generate a unique cache key from download parameters."""
    # Create a deterministic string representation
    key_str = json.dumps(params, sort_keys=True, default=str)
    # Hash it for a compact, safe filename
    return hashlib.md5(key_str.encode()).hexdigest()

def _get_cache_path(cache_key: str) -> Path:
    """Get the full path for a cached file."""
    return CACHE_DIR / f"{cache_key}.pkl"

def _get_cache_metadata_path(cache_key: str) -> Path:
    """Get the path for cache metadata."""
    return CACHE_DIR / f"{cache_key}.json"

def _is_cache_valid(cache_key: str) -> bool:
    """Check if cached data exists and is not expired."""
    cache_path = _get_cache_path(cache_key)
    metadata_path = _get_cache_metadata_path(cache_key)
    
    if not cache_path.exists() or not metadata_path.exists():
        return False
    
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Check if cache is expired
        cached_time = datetime.fromisoformat(metadata['cached_at'])
        max_age = timedelta(days=CACHE_MAX_AGE_DAYS)
        
        if datetime.now() - cached_time > max_age:
            # Cache expired, clean it up
            _remove_from_cache(cache_key)
            return False
        
        return True
    except (json.JSONDecodeError, KeyError, ValueError):
        # Corrupted metadata, clean up
        _remove_from_cache(cache_key)
        return False

def _save_to_cache(cache_key: str, data: Any, params: Dict[str, Any]):
    """Save data to cache with metadata."""
    _ensure_cache_dir()
    
    cache_path = _get_cache_path(cache_key)
    metadata_path = _get_cache_metadata_path(cache_key)
    
    # Clean up old cache if needed
    _cleanup_cache_if_needed()
    
    # Save the data
    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)
    
    # Save metadata
    metadata = {
        'cached_at': datetime.now().isoformat(),
        'params': params,
        'size_bytes': cache_path.stat().st_size
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)

def _load_from_cache(cache_key: str) -> Any:
    """Load data from cache."""
    cache_path = _get_cache_path(cache_key)
    with open(cache_path, 'rb') as f:
        return pickle.load(f)

def _remove_from_cache(cache_key: str):
    """Remove cached data and metadata."""
    cache_path = _get_cache_path(cache_key)
    metadata_path = _get_cache_metadata_path(cache_key)
    
    try:
        if cache_path.exists():
            cache_path.unlink()
        if metadata_path.exists():
            metadata_path.unlink()
    except OSError:
        pass

def _cleanup_cache_if_needed():
    """Clean up old cache files if total size exceeds limit."""
    if not CACHE_DIR.exists():
        return
    
    # Get all cache files with their ages
    cache_files = []
    total_size = 0
    
    for json_file in CACHE_DIR.glob('*.json'):
        try:
            with open(json_file, 'r') as f:
                metadata = json.load(f)
            
            cache_key = json_file.stem
            cache_path = _get_cache_path(cache_key)
            
            if cache_path.exists():
                cached_time = datetime.fromisoformat(metadata['cached_at'])
                size = cache_path.stat().st_size
                total_size += size
                cache_files.append((cache_key, cached_time, size))
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            continue
    
    # Check if we need to clean up
    total_size_mb = total_size / (1024 * 1024)
    
    if total_size_mb > CACHE_MAX_SIZE_MB:
        # Sort by age (oldest first)
        cache_files.sort(key=lambda x: x[1])
        
        # Remove oldest files until we're under the limit
        target_size = CACHE_MAX_SIZE_MB * 0.8 * 1024 * 1024  # Target 80% of max
        
        for cache_key, _, size in cache_files:
            if total_size <= target_size:
                break
            _remove_from_cache(cache_key)
            total_size -= size


# ============================================================================
# Data transport: CDAWeb subsets and MMS SDC files
# ============================================================================
# CDAWeb cuts server-side subsets, which suits survey data (SDC survey files
# span whole days). The LASP MMS Science Data Center serves the original CDF
# files, which suits burst data (one file per ~2.5 min segment, no server-side
# processing wait). Burst requests try the SDC first, everything else tries
# CDAWeb first, and each is the other's fallback, so an outage of one service
# does not stop the app.

SDC_API = "https://lasp.colorado.edu/mms/sdc/public/files/api/v1"
SDC_FILE_DIR = CACHE_DIR / "sdc_files"
SDC_FILE_CACHE_MB = int(os.environ.get('MMS_SDC_FILE_CACHE_MB', '2000'))
HTTP_TIMEOUT = (10, 120)  # (connect, read) seconds
SDC_INSTRUMENT_IDS = {"eis": "epd-eis"}  # SDC ids that differ from the app keys
SOURCE_LABELS = {'sdc': 'MMS SDC', 'cdaweb': 'CDAWeb'}


TT2000_FILL = np.iinfo(np.int64).min


def _epoch_to_datetime64(epoch) -> np.ndarray:
    """Convert CDF epochs to datetime64[ns], fast and exact.

    TT2000 (int64) is UTC nanoseconds plus a leap-second offset that is
    constant between leap seconds. The offset is taken from cdflib's exact
    per-point encode() at both ends of the array and applied to all samples.
    If the ends disagree (a leap second inside the data, e.g. 2016-12-31),
    every sample is encoded individually instead.

    Avoids cdfepoch.encode() on whole arrays (~70 s for 18 min of burst FGM)
    and cdfepoch.to_datetime(), which returns wrong dates for arrays longer
    than ~1000 samples in cdflib 1.3.8.
    """
    import cdflib
    epoch = np.asarray(epoch)
    if epoch.dtype == np.int64 and epoch.size:
        valid = epoch != TT2000_FILL
        if valid.any():
            ends = epoch[valid][[0, -1]]
            ends_utc = np.array(cdflib.cdfepoch.encode(ends), dtype='datetime64[ns]').view('int64')
            offsets = ends_utc - ends
            if offsets[0] == offsets[1]:
                out = (epoch + offsets[0]).view('datetime64[ns]')
                out[~valid] = np.datetime64('NaT')
                return out
    return np.array(cdflib.cdfepoch.encode(epoch), dtype='datetime64[ns]')


def _find_epoch_var(cdf, zvars: List[str], data_var: str) -> Optional[str]:
    """Return the epoch variable of data_var, from its DEPEND_0 attribute if present."""
    try:
        dep = cdf.varattsget(data_var).get('DEPEND_0')
        if isinstance(dep, str) and dep in zvars:
            return dep
    except Exception:
        pass
    for name in ('Epoch', 'epoch'):
        if name in zvars:
            return name
    return next((z for z in zvars if 'epoch' in z.lower()), None)


def _extract_cdf(
    path,
    var_names: List[str],
    var_patterns: List[str],
    start_time: datetime,
    end_time: datetime
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Read one variable and its epoch from a local CDF file, cut to [start, end]."""
    import cdflib
    try:
        cdf = cdflib.CDF(str(path))
        zvars = list(getattr(cdf.cdf_info(), 'zVariables', []))

        # Exact names only: a loose match would silently load the wrong variable
        var = next((v for v in var_names if v in zvars), None)
        if var is None:
            return None, None

        epoch_var = _find_epoch_var(cdf, zvars, var)
        if epoch_var is None:
            return None, None

        epoch = cdf.varget(epoch_var)
        if epoch is None or len(epoch) == 0:
            return None, None
        times = _epoch_to_datetime64(epoch)
        mask = (times >= np.datetime64(start_time)) & (times <= np.datetime64(end_time))
        idx = np.flatnonzero(mask)
        if not idx.size:
            return None, None
        # Read only the records inside the window: burst files hold far more
        # samples than a short interval needs.
        first, last = int(idx[0]), int(idx[-1])
        data = cdf.varget(var, startrec=first, endrec=last)
        if data is None:
            return None, None
        data = np.asarray(data)
        if data.ndim == 0:
            data = data.reshape(1)
        times, mask = times[first:last + 1], mask[first:last + 1]
        n = min(len(times), len(data))
        times, mask, data = times[:n], mask[:n], data[:n]
        if not mask.all():
            times, data = times[mask], data[mask]
        if data.ndim > 2:
            # Spectra: average over all but the time and last dimension
            data = np.nanmean(data, axis=tuple(range(1, data.ndim - 1)))
        return times, data
    except Exception as e:
        warnings.warn(f"Failed to read {path}: {e}")
        return None, None


def _concat_sorted(chunks: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate per-file chunks, sort by time and drop duplicate samples."""
    chunks.sort(key=lambda c: c[0][0])
    times = chunks[0][0] if len(chunks) == 1 else np.concatenate([c[0] for c in chunks])
    values = chunks[0][1] if len(chunks) == 1 else np.concatenate([c[1] for c in chunks])
    chunks.clear()  # release the per-file arrays before any further copies
    step = np.diff(times.view('int64'))
    if (step > 0).all():
        return times, values
    if (step < 0).any():
        order = np.argsort(times, kind='stable')
        times, values = times[order], values[order]
        step = np.diff(times.view('int64'))
    keep = np.ones(len(times), dtype=bool)
    keep[1:] = step > 0
    return times[keep], values[keep]


def _parallel_chunks(fn, items) -> List[Tuple[np.ndarray, np.ndarray]]:
    chunks = []
    if not items:
        return chunks
    with ThreadPoolExecutor(max_workers=min(MAX_DOWNLOAD_WORKERS, len(items))) as executor:
        for times, values in executor.map(fn, items):
            if times is not None and values is not None and len(times):
                chunks.append((times, values))
    return chunks


# --- CDAWeb -----------------------------------------------------------------

def _cdaweb_file(url: str, var_names, var_patterns, start_time, end_time):
    session = _get_requests_session()
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        with session.get(url, stream=True, timeout=HTTP_TIMEOUT) as response:
            response.raise_for_status()
            with open(tmp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        return _extract_cdf(tmp_path, var_names, var_patterns, start_time, end_time)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _load_via_cdaweb(dataset, var_names, var_patterns, start_time, end_time):
    from cdasws import CdasWs
    cdas = CdasWs(timeout=HTTP_TIMEOUT)  # one client per call: safe across threads
    status, result = cdas.get_data_file(dataset, var_names[:1], start_time, end_time)
    files = [d.get('Name') for d in (result or {}).get('FileDescription', []) if d.get('Name')]
    if not files:
        raise ValueError(f"no {dataset} files for this range (HTTP {status})")
    chunks = _parallel_chunks(
        lambda url: _cdaweb_file(url, var_names, var_patterns, start_time, end_time), files
    )
    if not chunks:
        raise ValueError(f"{dataset} files hold no data in this range")
    return _concat_sorted(chunks)


# --- MMS SDC (LASP) ---------------------------------------------------------

def _version_key(file_name: str) -> Tuple[str, Tuple[int, ...]]:
    stem, _, ver = file_name[:-4].rpartition('_v')
    return stem, tuple(int(x) for x in ver.split('.') if x.isdigit())


def _sdc_list_files(probe, instrument, rate, level, descriptor, start_time, end_time):
    """List the SDC files covering [start, end], latest version of each."""
    params = {
        'sc_ids': f'mms{probe}',
        'instrument_ids': SDC_INSTRUMENT_IDS.get(instrument, instrument),
        'data_rate_modes': rate,
        'data_levels': level,
        # Files are tagged by their start time: ask from the start of the day
        # so a daily or 2-hour file that began before start_time is included.
        'start_date': start_time.strftime('%Y-%m-%d'),
        'end_date': end_time.strftime('%Y-%m-%d-%H-%M-%S'),
    }
    if descriptor:
        params['descriptors'] = descriptor
    response = _get_requests_session().get(
        f"{SDC_API}/file_info/science", params=params, timeout=HTTP_TIMEOUT
    )
    response.raise_for_status()

    latest = {}
    for f in response.json().get('files', []):
        stem, ver = _version_key(f['file_name'])
        if stem not in latest or ver > latest[stem][0]:
            latest[stem] = (ver, f)
    files = sorted((v[1] for v in latest.values()), key=lambda f: f['timetag'])

    start_iso = start_time.strftime('%Y-%m-%dT%H:%M:%S')
    before = [f for f in files if f['timetag'] <= start_iso]
    after = [f for f in files if f['timetag'] > start_iso]
    return [(f['file_name'], int(f.get('file_size') or 0)) for f in before[-1:] + after]


def _sdc_fetch(file_name: str, size: int) -> Path:
    """Download one SDC file into the local file cache (reused across requests)."""
    SDC_FILE_DIR.mkdir(parents=True, exist_ok=True)
    path = SDC_FILE_DIR / file_name
    if path.exists() and (not size or path.stat().st_size == size):
        os.utime(path, None)
        return path
    tmp = path.with_name(f"{file_name}.{threading.get_ident()}.part")
    session = _get_requests_session()
    t0 = time.monotonic()
    with session.get(f"{SDC_API}/download/science", params={'file': file_name},
                     stream=True, timeout=HTTP_TIMEOUT) as response:
        response.raise_for_status()
        with open(tmp, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, path)
    _note_throughput(path.stat().st_size, time.monotonic() - t0)
    return path


# Measured SDC download speed (bytes/s), used for load-time estimates
# Measured SDC download rate (bytes/s). The default is what single files reach from LASP in
# practice (2.5 to 2.6 MB/s measured for 90 to 250 MB files); it adapts to each new download.
_throughput = {'bps': 2.5e6}
_FILE_OVERHEAD_S = 1.5   # query and connection set-up per file
_PARSE_BPS = 4e7         # reading CDF variables into arrays


def _note_throughput(nbytes: int, seconds: float):
    if nbytes > 2_000_000 and seconds > 0.2:
        _throughput['bps'] = 0.5 * _throughput['bps'] + 0.5 * (nbytes / seconds)


def download_estimate(sdc_specs: List[dict], start_time: datetime, end_time: datetime) -> Dict[str, float]:
    """Files a load would read: total size, size not yet in the local cache, expected seconds."""
    files = {}
    for spec in sdc_specs:
        spec = {k: (v.lower() if isinstance(v, str) else v) for k, v in spec.items()}
        for name, size in _sdc_list_files(start_time=start_time, end_time=end_time, **spec):
            files[name] = size
    todo = [size for name, size in files.items()
            if not ((SDC_FILE_DIR / name).exists() and (SDC_FILE_DIR / name).stat().st_size == size)]
    missing = sum(todo)
    # Parallel streams share the link, so several files gain little over one
    parallel = max(1, min(len(todo), MAX_DOWNLOAD_WORKERS)) ** 0.3
    seconds = (len(todo) * _FILE_OVERHEAD_S / parallel + missing / (_throughput['bps'] * parallel)
               + sum(files.values()) / _PARSE_BPS + (2.0 if todo else 0.0))
    return {'files': len(files), 'total': sum(files.values()), 'missing': missing, 'seconds': seconds}


def sdc_day_files(probe: str, instrument: str, rate: str, level: str, descriptor: Optional[str],
                  day: str) -> List[Tuple[str, int]]:
    """(start time ISO, size) of every file of one product that starts on this UTC day."""
    d0 = datetime.strptime(day, '%Y-%m-%d')
    params = {
        'sc_ids': f'mms{probe}', 'instrument_ids': SDC_INSTRUMENT_IDS.get(instrument, instrument),
        'data_rate_modes': rate, 'data_levels': level,
        'start_date': day, 'end_date': (d0 + timedelta(days=1)).strftime('%Y-%m-%d'),
    }
    if descriptor:
        params['descriptors'] = descriptor
    r = _get_requests_session().get(f"{SDC_API}/file_info/science", params=params, timeout=(5, 20))
    r.raise_for_status()
    latest = {}
    for f in r.json().get('files', []):
        stem, ver = _version_key(f['file_name'])
        if stem not in latest or ver > latest[stem][0]:
            latest[stem] = (ver, f)
    out = sorted((f['timetag'], int(f.get('file_size') or 0)) for _, f in latest.values())
    return [o for o in out if o[0][:10] == day]


def _trim_sdc_cache():
    """Keep the SDC file cache under MMS_SDC_FILE_CACHE_MB, oldest use first."""
    try:
        now = datetime.now().timestamp()
        for part in SDC_FILE_DIR.glob('*.part'):
            if now - part.stat().st_mtime > 3600:  # left behind by an interrupted download
                part.unlink(missing_ok=True)
        files = sorted(SDC_FILE_DIR.glob('*.cdf'), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        limit = SDC_FILE_CACHE_MB * 1024 * 1024
        while files and total > limit:
            p = files.pop(0)
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
    except OSError:
        pass


def _load_via_sdc(sdc_spec, var_names, var_patterns, start_time, end_time):
    files = _sdc_list_files(start_time=start_time, end_time=end_time, **sdc_spec)
    if not files:
        raise ValueError("no files in this interval")

    # Download in parallel, then parse one file at a time: parsing is CPU-bound
    # and parallel parsing multiplies peak memory (about 60 MB per burst file).
    with ThreadPoolExecutor(max_workers=min(MAX_DOWNLOAD_WORKERS, len(files))) as executor:
        paths = list(executor.map(lambda item: _sdc_fetch(*item), files))
    chunks = []
    for path in paths:
        times, values = _extract_cdf(path, var_names, var_patterns, start_time, end_time)
        if times is not None and values is not None and len(times):
            chunks.append((times, values))
    _trim_sdc_cache()
    if not chunks:
        raise ValueError("no samples in this interval")
    return _concat_sorted(chunks)


# When CDAWeb cannot be reached, skip it for a few minutes instead of paying
# the connection timeout on every request.
_CDAWEB_RETRY_AFTER = 300  # seconds
_cdaweb_down_until = 0.0


def _is_connection_failure(exc: Exception) -> bool:
    return isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout))


def _load_variable(cdaweb_dataset, sdc_spec, var_names, var_patterns, start_time, end_time):
    """Load one variable from the preferred source, falling back to the other.

    Returns (times, values, source_label).
    """
    sdc_spec = {k: (v.lower() if isinstance(v, str) else v) for k, v in sdc_spec.items()}
    attempts = [
        ('cdaweb', lambda: _load_via_cdaweb(cdaweb_dataset, var_names, var_patterns, start_time, end_time)),
        ('sdc', lambda: _load_via_sdc(sdc_spec, var_names, var_patterns, start_time, end_time)),
    ]
    if sdc_spec.get('rate') == 'brst':
        attempts.reverse()

    global _cdaweb_down_until
    errors = []
    for source, attempt in attempts:
        if source == 'cdaweb' and time.monotonic() < _cdaweb_down_until:
            errors.append("CDAWeb: could not be reached a moment ago, skipped")
            continue
        try:
            times, values = attempt()
            return times, values, SOURCE_LABELS[source]
        except Exception as e:
            if source == 'cdaweb' and _is_connection_failure(e):
                _cdaweb_down_until = time.monotonic() + _CDAWEB_RETRY_AFTER
            reason = "could not be reached" if _is_connection_failure(e) else str(e)
            errors.append(f"{SOURCE_LABELS[source]}: {reason}")
    raise ValueError("; ".join(errors))


def load_fgm_cdasws(
    trange: List[str],
    probe: str = '1',
    data_rate: str = 'srvy',
    level: str = 'l2',
    coord: str = 'gse'
) -> pd.DataFrame:

    """
    Download MMS FGM (Fluxgate Magnetometer) data using CDAWeb API.
    
    Downloads the CDF file and parses it directly with cdflib to avoid
    cdasws internal module detection issues. Uses server-side caching and 
    parallel downloads for improved performance.
    
    Args:
        trange: Time range as ['YYYY-MM-DD HH:MM:SS', 'YYYY-MM-DD HH:MM:SS']
        probe: MMS spacecraft number ('1', '2', '3', or '4')
        data_rate: Data rate ('brst', 'fast', 'slow', 'srvy')
        level: Data level ('l2', 'l1b', 'ql')
        coord: Coordinate system ('gse', 'gsm', 'dmpa', 'bcs', 'lmn')
    
    Returns:
        DataFrame with DatetimeIndex and columns ['Bx', 'By', 'Bz', 'Bt']
    """
    # Check cache first
    cache_params = {
        'instrument': 'fgm',
        'trange': trange,
        'probe': probe,
        'data_rate': data_rate,
        'level': level,
        'coord': coord
    }
    cache_key = _generate_cache_key(cache_params)
    
    if _is_cache_valid(cache_key):
        try:
            df = _load_from_cache(cache_key)
            print(f"[Cache] Loaded FGM data from cache ({len(df)} rows)")
            return df
        except Exception:
            # If cache loading fails, continue to download
            pass
            
    # --- LMN Transformation Logic ---
    if coord.lower() == 'lmn':
        st.info("Compute MVA: Downloading GSM data & Applying LMN Transformation...")
        try:
            # 1. Get GSM data (Base for MVA)
            # Check if GSM is in cache first to save download
            gsm_params = cache_params.copy()
            gsm_params['coord'] = 'gsm'
            gsm_cache_key = _generate_cache_key(gsm_params)
            
            df_gsm = None
            if _is_cache_valid(gsm_cache_key):
                try:
                    df_gsm = _load_from_cache(gsm_cache_key)
                except Exception:
                    pass
            
            if df_gsm is None:
                # Download GSM data using core function (bypassing recursion issues)
                df_gsm = _download_fgm_core(trange, probe, data_rate, level, 'gsm')
                # Cache the GSM data for future use
                try:
                    _save_to_cache(gsm_cache_key, df_gsm, gsm_params)
                except Exception:
                    pass
            
            # 2. Implement robust MVA using NumPy (avoids pyspedas/pytplot crash)
            # This is mathematically equivalent to mms_cotrans_lmn but safer

            # Extract vector components
            # Ensure we have standard vector components
            if all(c in df_gsm.columns for c in ['Bx', 'By', 'Bz']):
                vec_data = df_gsm[['Bx', 'By', 'Bz']].values
            else:
                vec_data = df_gsm.iloc[:, 0:3].values

            # Calculate Covariance Matrix of the magnetic field
            # M_uv = <Bu Bv> - <Bu><Bv>
            # Equiv to covariance of columns
            cov_matrix = np.cov(vec_data, rowvar=False)

            # Eigen decomposition
            # eigh is for Hermitian/symmetric matrices (covariance is symmetric)
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

            # Sort eigenvalues and vectors
            # np.linalg.eigh returns them in ascending order (min, inter, max)
            idx = eigenvalues.argsort()
            evecs_sorted = eigenvectors[:, idx]

            # Extract directions
            # n (min variance) is index 0
            # m (intermediate) is index 1
            # l (max variance) is index 2
            n_vec = evecs_sorted[:, 0]
            m_vec = evecs_sorted[:, 1]
            l_vec = evecs_sorted[:, 2]

            # Ensure right-handed system (L x M = N)
            # Check cross product
            if np.dot(np.cross(l_vec, m_vec), n_vec) < 0:
                # Flip 'n' to make it right-handed
                n_vec = -n_vec

            # Rotate data into LMN system
            # B_L = B . l
            # B_M = B . m
            # B_N = B . n
            bl = np.dot(vec_data, l_vec)
            bm = np.dot(vec_data, m_vec)
            bn = np.dot(vec_data, n_vec)

            # 3. Create LMN DataFrame
            data_lmn = np.column_stack((bl, bm, bn))
            times_lmn = df_gsm.index
            
            df_lmn = pd.DataFrame(data_lmn, index=times_lmn, columns=['BL', 'BM', 'BN'])
            df_lmn.index.name = 'time'
            df_lmn.attrs['source'] = df_gsm.attrs.get('source')
            
            # Calculate total field (should be invariant, match input)
            if 'Bt' in df_gsm.columns:
                df_lmn['Bt'] = df_gsm['Bt'].values
            else:
                df_lmn['Bt'] = np.sqrt(df_lmn['BL']**2 + df_lmn['BM']**2 + df_lmn['BN']**2)

            # 4. Cache & Return
            try:
                _save_to_cache(cache_key, df_lmn, cache_params)
            except Exception as e:
                warnings.warn(f"Failed to save to cache: {e}")
                
            return df_lmn

        except Exception as e:
            # Detailed error logging
            st.error(f"Manual MVA Calculation Failed: {str(e)}")
            raise e

    # Standard Download (GSE, GSM, DMPA, BCS)

    # Standard Download (GSE, GSM, DMPA, BCS)
    try:
        df = _download_fgm_core(trange, probe, data_rate, level, coord)
    except Exception as e:
         # Propagate the error clearly
         raise e
    
    # Save to server-side cache for future requests
    try:
        _save_to_cache(cache_key, df, cache_params)
        print(f"[Cache] Saved FGM data to cache ({len(df)} rows)")
    except Exception as e:
        warnings.warn(f"Failed to save to cache: {e}")
    
    return df


def _download_fgm_core(
    trange: List[str],
    probe: str,
    data_rate: str,
    level: str,
    coord: str
) -> pd.DataFrame:
    """Core download logic for FGM data (uncached)."""
    start_time = datetime.strptime(trange[0], '%Y-%m-%d %H:%M:%S')
    end_time = datetime.strptime(trange[1], '%Y-%m-%d %H:%M:%S')

    dataset = f"MMS{probe}_FGM_{data_rate.upper()}_{level.upper()}"
    var_name = f"mms{probe}_fgm_b_{coord}_{data_rate}_{level}"
    sdc_spec = dict(probe=probe, instrument='fgm', rate=data_rate, level=level, descriptor=None)

    try:
        times, values, source = _load_variable(dataset, sdc_spec, [var_name], [var_name], start_time, end_time)
    except ValueError as e:
        raise ValueError(
            f"No FGM data for MMS{probe} ({data_rate}/{level}) "
            f"in {trange[0]} to {trange[1]}. {e}"
        )

    if values.ndim == 1:
        columns = ['Bt']
        values = values.reshape(-1, 1)
    elif values.shape[1] == 3:
        columns = ['Bx', 'By', 'Bz']
    elif values.shape[1] == 4:
        columns = ['Bx', 'By', 'Bz', 'Bt']
    else:
        columns = [f'B{i}' for i in range(values.shape[1])]

    df = pd.DataFrame(values, index=pd.DatetimeIndex(times), columns=columns)
    df.index.name = 'time'
    if 'Bt' not in df.columns and 'Bx' in df.columns:
        df['Bt'] = np.sqrt(df['Bx']**2 + df['By']**2 + df['Bz']**2)
    df = df.replace(-1e31, np.nan)
    df.attrs['source'] = source
    return df


def check_cdasws_available() -> bool:
    """Check if cdasws is installed and importable."""
    try:
        from cdasws import CdasWs
        import cdflib
        return True
    except ImportError:
        return False


def load_mms_universal(
    instrument: str,
    trange: List[str],
    probe: str = '1',
    data_rate: str = 'srvy',
    level: str = 'l2',
    coord: str = 'gse',
    datatype: str = ''
) -> Dict[str, Any]:
    """FGM loader entry point (with LMN). Other instruments go through load_products()."""
    if instrument.lower() != 'fgm':
        raise ValueError("use load_products() with catalog.resolve() for this instrument")
    return {'FGM': load_fgm_cdasws(trange, probe, data_rate, level, coord)}


# ============================================================================
# Catalog-driven loading (all instruments except FGM)
# ============================================================================

def _read_energies(cdf, zvars, spec, first, last) -> Optional[np.ndarray]:
    """Energy centre of each channel: mean over telescopes/sensors and records."""
    energy = spec['energy']
    names = [z for z in zvars if re.match(energy, z)] if energy.startswith('^') else (
        [energy] if energy in zvars else [])
    tables = []
    for name in names:
        n_rec = cdf.varinq(name).Last_Rec + 1
        e = cdf.varget(name, startrec=first, endrec=last) if n_rec > last else cdf.varget(name)
        e = np.asarray(e, dtype=np.float64)
        tables.append(e.reshape(-1, e.shape[-1]) if e.ndim > 1 else e.reshape(1, -1))
    if not tables:
        return None
    width = min(t.shape[-1] for t in tables)
    stacked = np.concatenate([t[:, :width] for t in tables])
    stacked[stacked <= 0] = np.nan
    return np.nanmean(stacked, axis=0)


def _extract_spectrogram(path, spec: dict, start_time: datetime, end_time: datetime):
    """Omnidirectional spectrum from one CDF: mean over all matching telescopes or anodes.

    Returns (times, values[n_time, n_energy], energies) or (None, None, None).
    """
    import cdflib
    try:
        cdf = cdflib.CDF(str(path))
        zvars = list(getattr(cdf.cdf_info(), 'zVariables', []))
        names = [z for z in zvars if re.match(spec['pattern'], z)]
        if not names:
            return None, None, None
        epoch_var = _find_epoch_var(cdf, zvars, names[0])
        epoch = cdf.varget(epoch_var) if epoch_var else None
        if epoch is None or len(epoch) == 0:
            return None, None, None
        times = _epoch_to_datetime64(epoch)
        idx = np.flatnonzero((times >= np.datetime64(start_time)) & (times <= np.datetime64(end_time)))
        if not idx.size:
            return None, None, None
        first, last = int(idx[0]), int(idx[-1])
        times = times[first:last + 1]

        # Median over telescopes/sensors: robust to a single bad eye (FEEPS has
        # several, e.g. saturated low channels); sensors with no counts at all
        # in the window are dead and are skipped.
        stack = []
        for name in names:
            v = np.asarray(cdf.varget(name, startrec=first, endrec=last), dtype=np.float64)
            v[(v <= -1e30) | (v >= 1e30)] = np.nan
            if v.ndim > 2:  # e.g. HPCA flux [time, anode, energy]: average the anodes
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    v = np.nanmean(v, axis=tuple(range(1, v.ndim - 1)))
            v = v.reshape(len(times), -1)
            if len(names) > 1 and not np.nanmax(v, initial=0) > 0:
                continue
            stack.append(v)
        if not stack:
            return None, None, None
        width = min(v.shape[1] for v in stack)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values = (stack[0][:, :width] if len(stack) == 1
                      else np.nanmedian(np.stack([v[:, :width] for v in stack]), axis=0))
        del stack
        energies = _read_energies(cdf, zvars, spec, first, last)
        if energies is None or len(energies) < values.shape[1]:
            energies = np.arange(values.shape[1], dtype=np.float64)
        energies = energies[:values.shape[1]]
        if spec.get('drop_last'):
            values, energies = values[:, :-1], energies[:-1]
        return times, values, energies
    except Exception as e:
        warnings.warn(f"Failed to read {path}: {e}")
        return None, None, None


def _load_spectrogram_sdc(sdc_spec: dict, spec: dict, start_time: datetime, end_time: datetime):
    files = _sdc_list_files(start_time=start_time, end_time=end_time, **sdc_spec)
    if not files:
        raise ValueError("MMS SDC: no files in this interval")
    with ThreadPoolExecutor(max_workers=min(MAX_DOWNLOAD_WORKERS, len(files))) as executor:
        paths = list(executor.map(lambda item: _sdc_fetch(*item), files))
    chunks, energies = [], None
    for path in paths:
        times, values, e = _extract_spectrogram(path, spec, start_time, end_time)
        if times is None:
            continue
        if energies is None:
            energies = e
        width = min(len(energies), values.shape[1])
        energies = energies[:width]
        chunks.append((times, values[:, :width]))
    _trim_sdc_cache()
    if not chunks:
        raise ValueError("MMS SDC: no samples in this interval")
    width = min(c[1].shape[1] for c in chunks)
    chunks = [(t, v[:, :width]) for t, v in chunks]
    times, values = _concat_sorted(chunks)
    return times, values, energies[:width]


def _format_energy(e: float, unit: str) -> str:
    if unit == 'eV' and e >= 1000:
        return f"{e / 1000:.3g} keV"
    return f"{e:.3g} {unit}"


def load_product(product, trange: List[str]) -> pd.DataFrame:
    """Load one catalog Product into a DataFrame (disk-cached)."""
    cache_params = {'product': product.sdc, 'vars': product.variables, 'key': product.key,
                    'spec': product.spectrogram, 'trange': trange, 'kind': product.kind, 'v': 3}
    cache_key = _generate_cache_key(cache_params)
    if _is_cache_valid(cache_key):
        try:
            return _load_from_cache(cache_key)
        except Exception:
            pass

    start_time = datetime.strptime(trange[0], '%Y-%m-%d %H:%M:%S')
    end_time = datetime.strptime(trange[1], '%Y-%m-%d %H:%M:%S')

    if product.kind == 'spectrogram':
        times, values, energies = _load_spectrogram_sdc(product.sdc, product.spectrogram, start_time, end_time)
        unit = product.spectrogram.get('energy_unit', 'keV')
        cols, seen = [], set()
        for e in energies:
            name = _format_energy(float(e), unit)
            while name in seen:  # keep column names unique
                name += "'"
            seen.add(name)
            cols.append(name)
        df = pd.DataFrame(values, index=pd.DatetimeIndex(times, name='time'), columns=cols, copy=False)
        df.attrs.update(source='MMS SDC', energies=[float(e) for e in energies], energy_unit=unit)
    else:
        parts, source = [], None
        for var in product.variables:
            if product.cdaweb is None:
                t, v = _load_via_sdc(dict((k, (x.lower() if isinstance(x, str) else x))
                                          for k, x in product.sdc.items()),
                                     [var], [var], start_time, end_time)
                src = SOURCE_LABELS['sdc']
            else:
                t, v, src = _load_variable(product.cdaweb, product.sdc, [var], [var], start_time, end_time)
            v = np.asarray(v)
            parts.append((t, v.reshape(len(v), -1)))
            source = source or src
        times = parts[0][0]
        blocks = [parts[0][1]]
        for t, v in parts[1:]:
            if len(t) != len(times) or not np.array_equal(t, times):
                v = pd.DataFrame(v, index=t).reindex(times).to_numpy()
            blocks.append(v)
        values = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
        if values.dtype.kind != 'f':
            values = values.astype(np.float64)
        values[np.abs(values) >= 1e30] = np.nan
        cols = list(product.columns)[:values.shape[1]]
        values = values[:, :len(cols)]
        data = {c: values[:, i] for i, c in enumerate(cols)}
        if product.kind == 'vector' and len(cols) == 3:
            mag = {'B': 'Bt', 'E': 'Et', 'R': 'R'}.get(product.label, 'Vt')
            data[mag] = np.sqrt(np.einsum('ij,ij->i', values[:, :3], values[:, :3]))
        df = pd.DataFrame(data, index=pd.DatetimeIndex(times, name='time'), copy=False)
        df.attrs['source'] = source

    df.attrs.update(kind=product.kind, label=product.label, unit=product.unit, coord=product.coord)
    try:
        _save_to_cache(cache_key, df, cache_params)
    except Exception as e:
        warnings.warn(f"Failed to save to cache: {e}")
    return df


def load_products(products, trange: List[str]) -> Dict[str, pd.DataFrame]:
    """Load several products; keep the ones that load, fail only if none do."""
    out, errors = {}, []
    for product in products:
        try:
            out[product.key] = load_product(product, trange)
        except Exception as e:
            errors.append(f"{product.key}: {e}")
    if not out:
        raise ValueError("; ".join(errors))
    return out


# ============================================================================
# Data availability (MMS SDC)
# ============================================================================

def sdc_latest_date(probe: str, instrument: str, rate: str, level: str, descriptor: Optional[str]) -> Optional[str]:
    """Date (YYYY-MM-DD) of the newest public file for this product, or None."""
    today = datetime.utcnow().date()
    for days in (45, 200, 800):
        params = {
            'sc_ids': f'mms{probe}', 'instrument_ids': SDC_INSTRUMENT_IDS.get(instrument, instrument),
            'data_rate_modes': rate, 'data_levels': level,
            'start_date': (today - timedelta(days=days)).isoformat(),
            'end_date': (today + timedelta(days=1)).isoformat(),
        }
        if descriptor:
            params['descriptors'] = descriptor
        r = _get_requests_session().get(f"{SDC_API}/file_names/science", params=params, timeout=(5, 20))
        r.raise_for_status()
        names = [n for n in r.text.split(',') if n.strip()]
        dates = [m.group(1) for n in names if (m := re.search(r'_(\d{8})(\d{6})?_v', n))]
        if dates:
            d = max(dates)
            return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return None


def sdc_files_in_window(probe: str, instrument: str, rate: str, level: str, descriptor: Optional[str],
                        start_time: datetime, end_time: datetime) -> List[str]:
    """Start times (ISO) of the files that cover [start, end]."""
    params = {
        'sc_ids': f'mms{probe}', 'instrument_ids': SDC_INSTRUMENT_IDS.get(instrument, instrument),
        'data_rate_modes': rate, 'data_levels': level,
        'start_date': start_time.strftime('%Y-%m-%d'),
        'end_date': end_time.strftime('%Y-%m-%d-%H-%M-%S'),
    }
    if descriptor:
        params['descriptors'] = descriptor
    r = _get_requests_session().get(f"{SDC_API}/file_info/science", params=params, timeout=(5, 20))
    r.raise_for_status()
    tags = sorted({f['timetag'] for f in r.json().get('files', [])})
    start_iso = start_time.strftime('%Y-%m-%dT%H:%M:%S')
    before = [t for t in tags if t <= start_iso]
    return before[-1:] + [t for t in tags if t > start_iso]


def export_sdc_files(sdc_specs: List[dict], trange: List[str]) -> Tuple[str, str]:
    """The original SDC CDF files behind a loaded dataset: one CDF, or a zip of several."""
    start_time = datetime.strptime(trange[0], '%Y-%m-%d %H:%M:%S')
    end_time = datetime.strptime(trange[1], '%Y-%m-%d %H:%M:%S')
    files = []
    for spec in sdc_specs:
        spec = {k: (v.lower() if isinstance(v, str) else v) for k, v in spec.items()}
        files += _sdc_list_files(start_time=start_time, end_time=end_time, **spec)
    if not files:
        raise ValueError("no SDC files for this interval")
    with ThreadPoolExecutor(max_workers=min(MAX_DOWNLOAD_WORKERS, len(files))) as executor:
        paths = list(executor.map(lambda item: _sdc_fetch(*item), files))
    if len(paths) == 1:
        return str(paths[0]), paths[0].name
    stamp = start_time.strftime('%Y%m%d_%H%M%S')
    name = f"mms_{stamp}_{len(paths)}_files.zip"
    zip_path = Path(tempfile.mkdtemp(prefix="mms_export_")) / name
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:
        for p in paths:
            zf.write(p, arcname=p.name)
    return str(zip_path), name


# ============================================================================
# Mission events (burst segments, survey regions, mode changes)
# ============================================================================

SDC_EVENTS = "https://lasp.colorado.edu/mms/sdc/public/service/latis/mms_events_view.csv"


def sdc_events(start: datetime, end: datetime) -> pd.DataFrame:
    """Events from the SDC events database that start in [start, end).

    Columns: start, end (datetime64), type, sc ('mms' for the whole formation
    or 'mms1'..'mms4') and description, the SITL comment for burst segments.
    The same service backs mms_load_brst_segments / mms_load_sroi_segments in PySPEDAS.
    """
    query = ("?start_time_utc,end_time_utc,event_type,sc_id,description"
             f"&start_time_utc>={start:%Y-%m-%dT%H:%M:%S}&start_time_utc<{end:%Y-%m-%dT%H:%M:%S}")
    r = _get_requests_session().get(SDC_EVENTS + query, timeout=(5, 30))
    r.raise_for_status()
    import csv
    import io
    rows = list(csv.reader(io.StringIO(r.text)))[1:]
    # The description is the last field and may itself contain commas
    records = [(row[0], row[1], row[2], row[3], ",".join(row[4:]).strip()) for row in rows if len(row) >= 4]
    df = pd.DataFrame(records, columns=['start', 'end', 'type', 'sc', 'description'])
    df['start'] = pd.to_datetime(df['start'])
    df['end'] = pd.to_datetime(df['end'])
    return df.sort_values('start', ignore_index=True)


def burst_intervals(events: pd.DataFrame) -> pd.DataFrame:
    """Merge back-to-back burst segments that share a SITL comment into one interval."""
    seg = events[events['type'] == 'burst_segment'].sort_values('start')
    out = []
    for row in seg.itertuples(index=False):
        if out and row.description == out[-1]['comment'] and row.start <= out[-1]['end'] + pd.Timedelta(seconds=1):
            out[-1]['end'] = max(out[-1]['end'], row.end)
            out[-1]['segments'] += 1
        else:
            out.append({'start': row.start, 'end': row.end, 'segments': 1, 'comment': row.description})
    return pd.DataFrame(out, columns=['start', 'end', 'segments', 'comment'])


# --- OMNI solar wind (CDAWeb) -----------------------------------------------

CDAWEB_REST = "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/sp_phys/datasets"
# 1-min OMNI, time-shifted to the bow shock nose (King and Papitashvili 2005)
OMNI_VARS = {
    'F': 'B', 'BX_GSE': 'Bx', 'BY_GSM': 'By_GSM', 'BZ_GSM': 'Bz_GSM', 'flow_speed': 'V',
    'Vx': 'Vx', 'Vy': 'Vy', 'Vz': 'Vz', 'proton_density': 'n', 'T': 'T', 'Pressure': 'Pdyn',
    'Beta': 'beta', 'Mach_num': 'M_A', 'Mgs_mach_num': 'M_ms', 'BSN_x': 'BSN_x', 'BSN_y': 'BSN_y',
    'BSN_z': 'BSN_z', 'SYM_H': 'SYM_H',
}
OMNI_DIR = CACHE_DIR / 'omni'


def _omni_day(day: datetime) -> pd.DataFrame:
    """One UTC day of 1-min OMNI from the CDAWeb REST service, fill values as NaN."""
    import cdflib
    t0 = day.strftime('%Y%m%dT000000Z')
    t1 = (day + timedelta(days=1)).strftime('%Y%m%dT000000Z')
    url = f"{CDAWEB_REST}/OMNI_HRO_1MIN/data/{t0},{t1}/{','.join(OMNI_VARS)}"
    session = _get_requests_session()
    r = session.get(url, params={'format': 'cdf'}, headers={'Accept': 'application/json'},
                    timeout=HTTP_TIMEOUT)
    if r.status_code == 404:  # CDAWeb answers 404 for a range with no data
        raise ValueError(f"no OMNI data for {day:%Y-%m-%d}")
    r.raise_for_status()
    files = [f['Name'] for f in r.json().get('FileDescription', []) if f.get('Name')]
    if not files:
        raise ValueError(f"no OMNI data for {day:%Y-%m-%d}")
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        with session.get(files[0], timeout=HTTP_TIMEOUT) as resp:
            resp.raise_for_status()
            with open(tmp_path, 'wb') as f:
                f.write(resp.content)
        cdf = cdflib.CDF(tmp_path)
        zvars = set(cdf.cdf_info().zVariables)
        times = _epoch_to_datetime64(cdf.varget('Epoch'))
        cols = {}
        for var, name in OMNI_VARS.items():
            if var not in zvars:
                continue
            v = np.asarray(cdf.varget(var), dtype=np.float64)
            fill = cdf.varattsget(var).get('FILLVAL')
            if fill is not None:
                v[np.isclose(v, float(np.asarray(fill).ravel()[0]))] = np.nan
            v[np.abs(v) >= 9.99e4] = np.nan   # fill values are runs of 9s
            cols[name] = v
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    df = pd.DataFrame(cols, index=pd.DatetimeIndex(times, name='time'))
    for name in ('B', 'Bx', 'By_GSM', 'Bz_GSM', 'BSN_x', 'BSN_y', 'BSN_z'):
        if name in df:
            df.loc[df[name].abs() >= 9999, name] = np.nan
    for name, bad in (('n', 999), ('Pdyn', 99), ('M_A', 999), ('M_ms', 99), ('V', 9999), ('T', 9.99e6)):
        if name in df:
            df.loc[df[name] >= bad, name] = np.nan
    return df


def load_omni(start_time: datetime, end_time: datetime) -> pd.DataFrame:
    """1-min OMNI solar wind and indices for [start, end]. Whole days are cached on disk;
    the last 60 days are refetched after 12 hours, since OMNI fills in late."""
    OMNI_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    day = datetime(start_time.year, start_time.month, start_time.day)
    while day <= end_time:
        path = OMNI_DIR / f"omni_1min_{day:%Y%m%d}.pkl"
        recent = (datetime.now(timezone.utc).replace(tzinfo=None) - day).days < 60
        fresh = path.exists() and (not recent or time.time() - path.stat().st_mtime < 12 * 3600)
        if fresh:
            df = pd.read_pickle(path)
        else:
            try:
                df = _omni_day(day)
            except ValueError:  # not published yet (OMNI runs one to two months behind)
                df = None
            if df is not None:
                df.to_pickle(path)
        if df is not None:
            frames.append(df)
        day += timedelta(days=1)
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype='float64') for c in OMNI_VARS.values()},
                            index=pd.DatetimeIndex([], name='time'))
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    return df.loc[np.datetime64(start_time):np.datetime64(end_time)]
