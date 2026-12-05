"""
MMS data product catalog.

One table describes every product the app can load: which data rates and
datatypes exist for each instrument, the CDF variables that hold the data and
the units they come in. The download form and the loaders both read from it,
so the choices offered in the UI are exactly the ones the loaders can serve.

Rates, levels and datatypes follow the PySPEDAS MMS load routines
(pyspedas.projects.mms), restricted to the products that the public MMS
Science Data Center actually holds: only L2 (L3 for FSM) is public, and
FGM/SCM fast and slow survey files do not exist as separate L2 products.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Instrument:
    key: str
    name: str
    short: str
    desc: str
    level: str
    rates: Dict[str, List[str]]          # rate -> datatypes ([''] when none)
    sdc_id: str = ''                     # SDC instrument id when it differs from key
    coords: Dict[str, List[str]] = field(default_factory=dict)   # quantity -> coords
    quantities: Dict[str, List[str]] = field(default_factory=dict)  # datatype -> quantities
    species: Dict[str, List[str]] = field(default_factory=dict)     # datatype -> species
    rate_help: str = ''
    datatype_help: str = ''


INSTRUMENTS: Dict[str, Instrument] = {
    'fgm': Instrument(
        key='fgm', short='FGM', name='Fluxgate magnetometer (FGM)',
        desc='DC magnetic field vector. Survey 16 samples/s (8 in slow survey), burst 128 samples/s.',
        level='l2', rates={'srvy': [''], 'brst': ['']},
        coords={'B': ['gse', 'gsm', 'lmn']},
        rate_help='SRVY: 8 or 16 samples/s, whole orbit. BRST: 128 samples/s, selected intervals only.',
    ),
    'scm': Instrument(
        key='scm', short='SCM', name='Search-coil magnetometer (SCM)',
        desc='AC magnetic field waveform. Survey 32 samples/s, burst 8192 samples/s (SCB) or 16384 samples/s (SCHB).',
        level='l2', rates={'srvy': ['scsrvy'], 'brst': ['scb', 'schb']},
        coords={'B': ['gse']},
        rate_help='SRVY: 32 samples/s. BRST: 8192 samples/s (SCB) or 16384 samples/s (SCHB).',
        datatype_help='SCSRVY: survey waveform. SCB: burst waveform. SCHB: high-rate burst waveform, short snapshots.',
    ),
    'fsm': Instrument(
        key='fsm', short='FSM', name='Merged fluxgate and search-coil field (FSM)',
        desc='FGM and SCM merged into one magnetic field from DC to about 4 kHz, burst only, 8192 samples/s (L3).',
        level='l3', rates={'brst': ['8khz']},
        coords={'B': ['gse']},
        rate_help='Burst only. FSM is an L3 product served by the MMS SDC.',
    ),
    'edp': Instrument(
        key='edp', short='EDP', name='Electric field double probes (EDP)',
        desc='DC electric field and spacecraft potential. Fast survey 32 samples/s, slow 8, burst 8192.',
        level='l2', rates={'fast': ['dce', 'scpot'], 'slow': ['dce', 'scpot'], 'brst': ['dce', 'scpot']},
        coords={'E': ['gse', 'dsl']},
        quantities={'dce': ['E'], 'scpot': ['Spacecraft potential']},
        rate_help='FAST: 32 samples/s. SLOW: 8 samples/s. BRST: 8192 samples/s, selected intervals only.',
        datatype_help='DCE: DC electric field (mV/m). SCPOT: spacecraft potential (V), a proxy for electron density.',
    ),
    'edi': Instrument(
        key='edi', short='EDI', name='Electron drift instrument (EDI)',
        desc='Electric field and E×B drift velocity from electron gyro-orbit drift. Sparse, survey a few samples/min.',
        level='l2', rates={'srvy': ['efield'], 'brst': ['efield']},
        coords={'E': ['gse', 'gsm', 'dsl'], 'Drift velocity': ['gse', 'gsm', 'dsl']},
        quantities={'efield': ['E', 'Drift velocity']},
        rate_help='SRVY: whole orbit, where the beams lock on. BRST: selected intervals.',
    ),
    'fpi': Instrument(
        key='fpi', short='FPI', name='Fast plasma investigation (FPI)',
        desc='Ion (DIS) and electron (DES) moments and energy spectra. Fast 4.5 s; burst 150 ms ions, 30 ms electrons.',
        level='l2', rates={'fast': ['dis-moms', 'des-moms'], 'brst': ['dis-moms', 'des-moms']},
        coords={'Bulk velocity': ['gse', 'dbcs']},
        quantities={
            'dis-moms': ['Bulk velocity', 'Number density', 'Temperature', 'Energy spectrogram'],
            'des-moms': ['Bulk velocity', 'Number density', 'Temperature', 'Energy spectrogram'],
        },
        rate_help='FAST: 4.5 s for both species. BRST: 150 ms ions, 30 ms electrons, selected intervals.',
        datatype_help='DIS-MOMS: ion moments. DES-MOMS: electron moments.',
    ),
    'hpca': Instrument(
        key='hpca', short='HPCA', name='Hot plasma composition analyzer (HPCA)',
        desc='Ion composition: H⁺, He⁺, He⁺⁺ and O⁺ moments (10 s) and energy spectra (1 eV to 40 keV).',
        level='l2', rates={'srvy': ['moments', 'ion'], 'brst': ['moments', 'ion']},
        coords={'Bulk velocity': ['gse', 'gsm']},
        quantities={'moments': ['Number density', 'Bulk velocity', 'Temperature'],
                    'ion': ['Energy spectrogram']},
        species={'moments': ['hplus', 'heplus', 'heplusplus', 'oplus'],
                 'ion': ['hplus', 'heplus', 'heplusplus', 'oplus']},
        datatype_help='MOMENTS: density, velocity and temperature per species. ION: differential flux per energy.',
    ),
    'feeps': Instrument(
        key='feeps', short='FEEPS', name="Fly's Eye energetic particle sensor (FEEPS)",
        desc='Energetic electrons (about 50 to 500 keV) and ions (about 70 to 600 keV), omnidirectional intensity spectra.',
        level='l2', rates={'srvy': ['electron', 'ion'], 'brst': ['electron', 'ion']},
        quantities={'electron': ['Energy spectrogram'], 'ion': ['Energy spectrogram']},
        rate_help='SRVY: one spectrum per spin sector (about 2.5 s). BRST: about 0.3 s.',
        datatype_help='ELECTRON or ION intensity. Survey files are large (90 to 250 MB per day).',
    ),
    'eis': Instrument(
        key='eis', short='EIS', name='Energetic ion spectrometer (EIS)',
        desc='Energetic ion composition (H⁺, He, O, about 20 keV to 1 MeV) and electrons, omnidirectional flux spectra.',
        level='l2', sdc_id='epd-eis',
        rates={'srvy': ['extof', 'phxtof', 'electronenergy'], 'brst': ['extof', 'phxtof']},
        quantities={'extof': ['Energy spectrogram'], 'phxtof': ['Energy spectrogram'],
                    'electronenergy': ['Energy spectrogram']},
        species={'extof': ['proton', 'helium', 'oxygen'], 'phxtof': ['proton', 'oxygen'],
                 'electronenergy': ['electron']},
        datatype_help='EXTOF: energy by time of flight, higher energies. PHXTOF: pulse height by time of flight, lower energies. ELECTRONENERGY: electrons.',
    ),
    'mec': Instrument(
        key='mec', short='MEC', name='Magnetic ephemeris and coordinates (MEC)',
        desc='Spacecraft position and velocity, 30 s, with a magnetic field model for footpoints and L-shell.',
        level='l2', rates={'srvy': ['epht89q', 'epht89d', 'ephts04d']},
        coords={'Position': ['gse', 'gsm', 'sm', 'geo'], 'Velocity': ['gse', 'gsm', 'sm', 'geo']},
        quantities={'epht89q': ['Position', 'Velocity'], 'epht89d': ['Position', 'Velocity'],
                    'ephts04d': ['Position', 'Velocity']},
        datatype_help='Field model used for the magnetic quantities: T89 (Kp-based, quiet or dynamic) or TS04. Position and velocity are the same in all three.',
    ),
}

SPECIES_LABELS = {
    'hplus': 'H⁺', 'heplus': 'He⁺', 'heplusplus': 'He⁺⁺', 'oplus': 'O⁺',
    'proton': 'H⁺ (proton)', 'helium': 'He', 'oxygen': 'O', 'electron': 'Electron',
}

RATE_LABELS = {'srvy': 'SRVY', 'fast': 'FAST', 'slow': 'SLOW', 'brst': 'BRST'}


def coords_for(inst: Instrument, quantity: Optional[str]) -> List[str]:
    """Coordinate systems offered for this quantity ([] when fixed or not applicable)."""
    if not inst.coords:
        return []
    if quantity and quantity in inst.coords:
        return inst.coords[quantity]
    if not inst.quantities:
        return next(iter(inst.coords.values()))
    return []


def quantities_for(inst: Instrument, datatype: str) -> List[str]:
    return inst.quantities.get(datatype, [])


@dataclass
class Product:
    """A resolved request: everything a loader needs for one dataset."""
    key: str                 # dataset label shown in the app, e.g. 'DIS', 'FEEPS'
    kind: str                # 'vector', 'scalar' or 'spectrogram'
    label: str               # physical symbol for axis titles, e.g. 'B', 'V', 'N'
    unit: str
    sdc: dict                # probe, instrument, rate, level, descriptor
    cdaweb: Optional[str]    # CDAWeb dataset id, or None when SDC only
    variables: List[str]     # vector/scalar: one variable per column group
    columns: List[str]
    coord: str = ''
    spectrogram: Optional[dict] = None   # pattern, energy variable(s), options


def resolve(instrument: str, probe: str, rate: str, datatype: str = '', quantity: str = '',
            species: str = '', coord: str = 'gse') -> List[Product]:
    """Turn form choices into the Product(s) to load (FPI 'both species' gives two)."""
    inst = INSTRUMENTS[instrument]
    p, r, lvl, dt, c = probe, rate, inst.level, datatype, (coord or 'gse').lower()
    sdc = dict(probe=p, instrument=inst.sdc_id or inst.key, rate=r, level=lvl, descriptor=dt or None)
    up = lambda s: s.upper()

    if instrument == 'scm':
        return [Product('SCM', 'vector', 'B', 'nT', sdc, f'MMS{p}_SCM_{up(r)}_L2_{up(dt)}',
                        [f'mms{p}_scm_acb_gse_{dt}_{r}_l2'], ['Bx', 'By', 'Bz'], 'GSE')]

    if instrument == 'fsm':
        return [Product('FSM', 'vector', 'B', 'nT', sdc, None,
                        [f'mms{p}_fsm_b_gse_brst_l3'], ['Bx', 'By', 'Bz'], 'GSE')]

    if instrument == 'edp':
        ds = f'MMS{p}_EDP_{up(r)}_L2_{up(dt)}'
        if dt == 'scpot':
            return [Product('EDP', 'scalar', 'V_sc', 'V', sdc, ds,
                            [f'mms{p}_edp_scpot_{r}_l2'], ['Vsc'])]
        return [Product('EDP', 'vector', 'E', 'mV/m', sdc, ds,
                        [f'mms{p}_edp_dce_{c}_{r}_l2'], ['Ex', 'Ey', 'Ez'], up(c))]

    if instrument == 'edi':
        ds = f'MMS{p}_EDI_{up(r)}_L2_{up(dt)}'
        if quantity == 'Drift velocity':
            return [Product('EDI', 'vector', 'V_ExB', 'km/s', sdc, ds,
                            [f'mms{p}_edi_vdrift_{c}_{r}_l2'], ['Vx', 'Vy', 'Vz'], up(c))]
        return [Product('EDI', 'vector', 'E', 'mV/m', sdc, ds,
                        [f'mms{p}_edi_e_{c}_{r}_l2'], ['Ex', 'Ey', 'Ez'], up(c))]

    if instrument == 'fpi':
        products = []
        for dtype in ([dt] if dt else ['dis-moms', 'des-moms']):
            s = dtype[:3]
            key = s.upper()
            sp_sdc = dict(sdc, descriptor=dtype)
            ds = f'MMS{p}_FPI_{up(r)}_L2_{up(dtype)}'
            if quantity == 'Number density':
                products.append(Product(key, 'scalar', 'N', 'cm⁻³', sp_sdc, ds,
                                        [f'mms{p}_{s}_numberdensity_{r}'], ['N']))
            elif quantity == 'Temperature':
                products.append(Product(key, 'scalar', 'T', 'eV', sp_sdc, ds,
                                        [f'mms{p}_{s}_temppara_{r}', f'mms{p}_{s}_tempperp_{r}'],
                                        ['T_par', 'T_perp']))
            elif quantity == 'Energy spectrogram':
                products.append(Product(key, 'spectrogram', 'Energy flux', 'keV/(cm² s sr keV)', sp_sdc, None,
                                        [], [], spectrogram=dict(
                                            pattern=rf'^mms{p}_{s}_energyspectr_omni_{r}$',
                                            energy=f'mms{p}_{s}_energy_{r}', energy_unit='eV')))
            else:
                products.append(Product(key, 'vector', 'V', 'km/s', sp_sdc, ds,
                                        [f'mms{p}_{s}_bulkv_{c}_{r}'], ['Vx', 'Vy', 'Vz'], up(c)))
        return products

    if instrument == 'hpca':
        sp = species or 'hplus'
        ds = f'MMS{p}_HPCA_{up(r)}_L2_{up(dt)}'
        name = f"HPCA {SPECIES_LABELS.get(sp, sp)}"
        if dt == 'ion':
            return [Product(name, 'spectrogram', 'Flux', '1/(cm² s sr eV)', sdc, None, [], [],
                            spectrogram=dict(pattern=rf'^mms{p}_hpca_{sp}_flux$',
                                             energy=f'mms{p}_hpca_ion_energy', energy_unit='eV'))]
        if quantity == 'Bulk velocity':
            var = f'mms{p}_hpca_{sp}_ion_bulk_velocity' + ('_GSM' if c == 'gsm' else '')
            return [Product(name, 'vector', 'V', 'km/s', sdc, ds, [var], ['Vx', 'Vy', 'Vz'], up(c))]
        if quantity == 'Temperature':
            return [Product(name, 'scalar', 'T', 'eV', sdc, ds,
                            [f'mms{p}_hpca_{sp}_scalar_temperature'], ['T'])]
        return [Product(name, 'scalar', 'N', 'cm⁻³', sdc, ds,
                        [f'mms{p}_hpca_{sp}_number_density'], ['N'])]

    if instrument == 'feeps':
        sp = dt or 'electron'
        return [Product(f'FEEPS {sp}', 'spectrogram', 'Intensity', '1/(cm² s sr keV)', sdc, None, [], [],
                        spectrogram=dict(
                            pattern=rf'^mms{p}_epd_feeps_{r}_l2_{sp}_(top|bottom)_intensity_sensorid_\d+$',
                            energy=rf'^mms{p}_epd_feeps_{r}_l2_{sp}_(top|bottom)_energy_centroid_sensorid_\d+$',
                            energy_unit='keV',
                            # The highest FEEPS channel is an integral channel, not a band
                            drop_last=True))]

    if instrument == 'eis':
        sp = species or INSTRUMENTS['eis'].species.get(dt, ['proton'])[0]
        return [Product(f'EIS {sp}', 'spectrogram', 'Flux', '1/(cm² s sr keV)', sdc, None, [], [],
                        spectrogram=dict(
                            pattern=rf'^mms{p}_epd_eis_{r}_l2_{dt}_{sp}_P\d_flux_t[0-5]$',
                            energy=rf'^mms{p}_epd_eis_{r}_l2_{dt}_{sp}_t[0-5]_energy$',
                            energy_unit='keV'))]

    if instrument == 'mec':
        ds = f'MMS{p}_MEC_{up(r)}_L2_{up(dt)}'
        if quantity == 'Velocity':
            return [Product('MEC', 'vector', 'V', 'km/s', sdc, ds,
                            [f'mms{p}_mec_v_{c}'], ['Vx', 'Vy', 'Vz'], up(c))]
        return [Product('MEC', 'vector', 'R', 'km', sdc, ds,
                        [f'mms{p}_mec_r_{c}'], ['X', 'Y', 'Z'], up(c))]

    raise ValueError(f"Unknown instrument: {instrument}")
