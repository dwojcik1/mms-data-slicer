"""Journal-ready export of the Plotly figures: redrawn with Matplotlib at a fixed column
width and font size, saved as PDF or SVG.

Matplotlib is imported only when a file is requested, so the pages do not pay for it.
"""
import io
import re

import numpy as np

# Column widths in mm (AGU, APS, Elsevier and A&A all sit within a few mm of these)
WIDTHS_MM = {'Single column': 88.0, 'Double column': 180.0}

_DASH = {'solid': '-', 'dash': '--', 'dot': ':', 'dashdot': '-.', 'longdash': '--', 'longdashdot': '-.'}
_MARKER = {'circle': 'o', 'square': 's', 'diamond': 'D', 'triangle-up': '^', 'triangle-down': 'v',
           'cross': 'P', 'x': 'X', 'star': '*'}
_PX = 0.55          # Plotly screen pixels to points for line widths and marker sizes


def default_height_mm(fig, width_mm: float) -> float:
    """A height that keeps the figure's proportions readable at the chosen width."""
    h = float(fig.layout.height or 460)
    if width_mm < 120:
        return round(width_mm * 0.75 * max(1.0, h / 460))
    return round(width_mm * 0.45 * max(1.0, h / 460))


def _text(s) -> str:
    """Plotly HTML labels to Matplotlib text: <sub>/<sup> to mathtext, tags dropped."""
    if s is None:
        return ''
    s = str(s).replace('$', r'\$')
    s = re.sub(r'<br\s*/?>', '\n', s)
    s = re.sub(r'<sub>(.*?)</sub>', lambda m: r'$_{\mathregular{' + _math(m.group(1)) + '}}$', s)
    s = re.sub(r'<sup>(.*?)</sup>', lambda m: r'$^{\mathregular{' + _math(m.group(1)) + '}}$', s)
    return re.sub(r'<[^>]+>', '', s)


def _math(s: str) -> str:
    s = re.sub(r'<[^>]+>', '', s)
    return s.replace(' ', r'\ ').replace('−', '-').replace('{', r'\{').replace('}', r'\}')


def _arr(v):
    """Trace data as a NumPy array, decoding Plotly's typed-array form ({'dtype', 'bdata', 'shape'})."""
    if v is None:
        return None
    if isinstance(v, dict) and 'bdata' in v:
        import base64
        a = np.frombuffer(base64.b64decode(v['bdata']), dtype=np.dtype(v['dtype']))
        shape = v.get('shape')
        if shape:
            a = a.reshape([int(x) for x in str(shape).split(',')] if isinstance(shape, str) else shape)
        return a
    return np.asarray(v)


def _color(c, default='black'):
    """Plotly colour strings ('#rrggbb', 'rgb(...)', 'rgba(...)', names) to Matplotlib."""
    if c is None:
        return default
    if isinstance(c, str) and c.startswith('rgb'):
        nums = [float(x) for x in re.findall(r'[\d.]+', c)]
        rgb = [x / 255 for x in nums[:3]]
        return tuple(rgb + ([nums[3]] if len(nums) > 3 else []))
    return c


def _ref_axis(ref: str):
    """'x2 domain' -> ('x2', True); 'paper' -> (None, True); 'y' -> ('y', False)."""
    ref = ref or ''
    if ref == 'paper':
        return None, True
    name, _, rest = ref.partition(' ')
    return name, rest == 'domain'


def _colormap(scale):
    from matplotlib.colors import LinearSegmentedColormap
    import plotly.colors as pc
    if isinstance(scale, str):
        scale = pc.get_colorscale(scale)
    stops = [(float(v), _color(c)) for v, c in scale]
    return LinearSegmentedColormap.from_list('plotly', stops)


def to_matplotlib(fig, width_mm: float, height_mm: float, font_pt: float = 8.0):
    """Redraw a Plotly figure with Matplotlib. Titles are left out: journals set them in the caption."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    rc = {'font.family': 'sans-serif',
          'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
          'font.size': font_pt, 'axes.labelsize': font_pt, 'xtick.labelsize': font_pt - 1,
          'ytick.labelsize': font_pt - 1, 'legend.fontsize': font_pt - 1, 'axes.linewidth': 0.6,
          'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
          'ytick.minor.width': 0.4, 'xtick.direction': 'out', 'ytick.direction': 'out',
          'mathtext.default': 'regular', 'pdf.fonttype': 42, 'svg.fonttype': 'none'}
    lay = fig.layout
    with plt.rc_context(rc):
        mfig = Figure(figsize=(width_mm / 25.4, height_mm / 25.4))
        # Plot area inside fixed margins (mm), split by the Plotly axis domains
        # Room for the y titles: one text line is about 1.4 × the font size
        lines = max([1] + [str(lay[k].title.text or '').count('<br>') + 1 for k in lay
                           if k.startswith('yaxis') and lay[k].title])
        left = (9 + 1.4 * font_pt * 0.3528 * lines) / width_mm
        right, bottom, top = 1 - 3 / width_mm, 10 / height_mm, 1 - 4 / height_mm
        has_bar = any(getattr(t, 'type', '') == 'heatmap' and t.showscale is not False for t in fig.data)
        if has_bar:
            right = 1 - 17 / width_mm
        axes, xinfo, yinfo = {}, {}, {}

        def axis_obj(name):
            return lay[name.replace('x', 'xaxis').replace('y', 'yaxis')] if name else None

        pairs = []
        for t in fig.data:
            pair = (t.xaxis or 'x', t.yaxis or 'y')
            if pair not in pairs:
                pairs.append(pair)
        if not pairs:
            pairs = [('x', 'y')]
        for xa, ya in pairs:
            xo, yo = axis_obj(xa), axis_obj(ya)
            if yo is not None and yo.overlaying:
                base = next((a for (bx, by), a in axes.items() if by == yo.overlaying), None)
                if base is not None:
                    ax = base.twinx()
                    axes[(xa, ya)] = ax
                    yinfo[ya] = 'twin'
                    continue
            xd = list(xo.domain) if xo is not None and xo.domain else [0, 1]
            yd = list(yo.domain) if yo is not None and yo.domain else [0, 1]
            x0, x1 = left + xd[0] * (right - left), left + xd[1] * (right - left)
            y0, y1 = bottom + yd[0] * (top - bottom), bottom + yd[1] * (top - bottom)
            # leave room for tick labels between stacked or side-by-side panels
            if xd[0] > 0:
                x0 += 10 / width_mm
            if yd[1] < 1:
                y1 -= 1.5 / height_mm
            axes[(xa, ya)] = mfig.add_axes([x0, y0, x1 - x0, y1 - y0])

        for t in fig.data:
            ax = axes[(t.xaxis or 'x', t.yaxis or 'y')]
            kind = t.type
            vis = t.visible
            if vis is False or vis == 'legendonly':
                continue
            label = _text(t.name) if (t.name and t.showlegend is not False and lay.showlegend is not False) \
                else '_nolegend_'
            alpha = t.opacity if t.opacity is not None else 1.0
            if kind in ('scatter', 'scattergl'):
                y = _arr(t.y)
                x = _arr(t.x) if t.x is not None else np.arange(len(y))
                mode = t.mode or 'lines'
                line = t.line or {}
                color = _color(line.color or (t.marker.color if t.marker and isinstance(t.marker.color, str)
                                              else None), None)
                ls = _DASH.get(line.dash or 'solid', '-') if 'lines' in mode else 'none'
                lw = (line.width if line.width is not None else 2) * _PX
                mk, ms, mfc = 'none', 0, None
                if 'markers' in mode and t.marker:
                    sym = str(t.marker.symbol or 'circle')
                    mk = _MARKER.get(sym.replace('-open', ''), 'o')
                    ms = (t.marker.size if isinstance(t.marker.size, (int, float)) else 6) * _PX
                    mfc = 'none' if sym.endswith('-open') else None
                if t.fill in ('toself', 'tonexty', 'tozeroy'):
                    fc = _color(t.fillcolor, color or 'grey')
                    if t.fill == 'tozeroy':
                        ax.fill_between(x, y, 0, color=fc, lw=0, label=label)
                    else:
                        ax.fill(x, y, color=fc, lw=0, label=label)
                    if ls == 'none' or (line.width == 0):
                        continue
                err = t.error_y
                if err is not None and err.visible and err.array is not None:
                    ax.errorbar(x, y, yerr=_arr(err.array), fmt='none',
                                ecolor=_color(err.color, color or 'black'), elinewidth=0.5, capsize=1.2,
                                alpha=alpha)
                ax.plot(x, y, linestyle=ls, linewidth=lw, marker=mk, markersize=ms, color=color,
                        markerfacecolor=mfc, markeredgewidth=0.5, alpha=alpha, label=label)
            elif kind == 'bar':
                x, y = _arr(t.x), _arr(t.y)
                w = t.width if t.width is not None else (np.median(np.diff(x)) if len(x) > 1 else 1)
                col = t.marker.color if t.marker and isinstance(t.marker.color, str) else 'grey'
                ax.bar(x, y, width=w, color=_color(col), alpha=alpha, label=label, linewidth=0)
            elif kind == 'heatmap':
                z = np.asarray(_arr(t.z), dtype=float)
                x = _arr(t.x) if t.x is not None else np.arange(z.shape[1])
                y = _arr(t.y) if t.y is not None else np.arange(z.shape[0])
                if z.ndim == 2 and z.shape[1] > 2000:      # beyond print resolution: thin the columns
                    k = int(np.ceil(z.shape[1] / 2000))
                    z, x = z[:, ::k], x[::k]
                cmap = _colormap(t.colorscale or 'Viridis')
                im = ax.pcolormesh(x, y, z, shading='nearest', cmap=cmap, vmin=t.zmin, vmax=t.zmax,
                                   rasterized=True)
                if t.showscale is not False:
                    # Colour bar in the right margin, so stacked panels keep one common width
                    pos = ax.get_position()
                    cax = mfig.add_axes([pos.x1 + 2 / width_mm, pos.y0, 2.5 / width_mm, pos.height])
                    cb = mfig.colorbar(im, cax=cax)
                    cbt = t.colorbar.title.text if t.colorbar and t.colorbar.title else ''
                    cb.set_label(_text(cbt).replace('\n', ' '))
                    cb.outline.set_linewidth(0.5)

        # Axes: scale, range, titles
        for (xa, ya), ax in axes.items():
            for name, setter, lim, lab in ((xa, ax.set_xscale, ax.set_xlim, ax.set_xlabel),
                                           (ya, ax.set_yscale, ax.set_ylim, ax.set_ylabel)):
                o = axis_obj(name)
                if o is None:
                    continue
                log = o.type == 'log'
                if log:
                    setter('log')
                if o.range is not None and o.autorange is not True:
                    r = list(o.range)
                    if o.type != 'date':
                        lim(*(10 ** np.asarray(r, float) if log else r))
                lab(_text(o.title.text if o.title else ''))
                if o.showticklabels is False:
                    (ax.xaxis if name.startswith('x') else ax.yaxis).set_ticklabels([])
            ax.tick_params(which='both', top=False, right=False)
            xs = [_arr(t.x) for t in fig.data if (t.xaxis or 'x') == xa and t.x is not None]
            if any(np.issubdtype(x.dtype, np.datetime64) for x in xs if x.size) or \
                    (axis_obj(xa) is not None and axis_obj(xa).type == 'date'):
                import matplotlib.dates as mdates
                loc = mdates.AutoDateLocator(minticks=3, maxticks=max(4, int(width_mm / 22)))
                ax.xaxis.set_major_locator(loc)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))

        # Stacked panels: one time axis, labelled on the bottom panel only
        columns = {}
        for (xa, ya), ax in axes.items():
            if (yinfo.get(ya) or '') == 'twin':
                continue
            p = ax.get_position()
            columns.setdefault((round(p.x0, 3), round(p.x1, 3)), []).append(ax)
        for group in columns.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda a: a.get_position().y0)
            for ax in group[1:]:
                ax.set_xlim(group[0].get_xlim())
                ax.tick_params(axis='x', labelbottom=False)
                ax.set_xlabel('')

        # Shapes: spans and reference lines
        for s in lay.shapes or ():
            xn, xdom = _ref_axis(s.xref)
            yn, ydom = _ref_axis(s.yref)
            ax = next((a for (bx, by), a in axes.items() if (xn is None or bx == xn) and (yn is None or by == yn)),
                      None)
            if ax is None:
                continue
            line = s.line or {}
            kw = dict(color=_color(line.color, '#888'), lw=(line.width if line.width is not None else 1) * _PX,
                      ls=_DASH.get(line.dash or 'solid', '-'))
            fill = dict(color=_color(s.fillcolor, 'lightgrey'), lw=0, zorder=0)
            if s.opacity is not None:
                fill['alpha'] = s.opacity
            if s.type == 'rect' and not xdom and ydom:
                ax.axvspan(s.x0, s.x1, **fill)
            elif s.type == 'rect' and xdom and not ydom:
                ax.axhspan(s.y0, s.y1, **fill)
            elif s.type == 'line' and xdom and not ydom and s.y0 == s.y1:
                ax.axhline(s.y0, **kw)
            elif s.type == 'line' and ydom and not xdom and s.x0 == s.x1:
                ax.axvline(s.x0, **kw)
            elif s.type == 'line' and not xdom and not ydom:
                ax.plot([s.x0, s.x1], [s.y0, s.y1], **kw)

        # Text annotations placed against data or axes
        for a in lay.annotations or ():
            if not a.text:
                continue
            xn, xdom = _ref_axis(a.xref)
            yn, ydom = _ref_axis(a.yref)
            ax = next((b for (bx, by), b in axes.items() if (xn is None or bx == xn) and (yn is None or by == yn)),
                      None)
            if ax is None or xn is None and yn is None:
                continue
            xo, yo = axis_obj(xn), axis_obj(yn)
            x, y = a.x, a.y
            if not xdom and xo is not None and xo.type == 'log' and x is not None:
                x = 10 ** float(x)
            if not ydom and yo is not None and yo.type == 'log' and y is not None:
                y = 10 ** float(y)
            tr = ax.get_xaxis_transform() if (not xdom and ydom) else \
                ax.get_yaxis_transform() if (xdom and not ydom) else \
                ax.transAxes if (xdom and ydom) else ax.transData
            ha = {'left': 'left', 'right': 'right'}.get(a.xanchor, 'center')
            va = {'top': 'top', 'bottom': 'bottom'}.get(a.yanchor, 'center')
            ax.text(x, y, _text(a.text), transform=tr, ha=ha, va=va, fontsize=font_pt - 1,
                    color=_color(a.font.color if a.font else None, 'black'), clip_on=False)

        for group in columns.values():
            if len(group) > 1:
                mfig.align_ylabels(group)
        for ax in axes.values():
            handles, labels = ax.get_legend_handles_labels()
            if labels:
                ax.legend(frameon=True, framealpha=0.85, facecolor='white', edgecolor='none',
                          handlelength=1.6, borderaxespad=0.3, loc='best')
                break
    return mfig


def _fit_margins(mfig, pad_mm: float = 1.0):
    """Shift and resize the axes so tick labels, axis titles and colour bars fit inside the page
    without changing the page size (journals ask for exact widths)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox
    canvas = FigureCanvasAgg(mfig)
    W, H = mfig.bbox.width, mfig.bbox.height
    pad = pad_mm / 25.4 * mfig.dpi
    for _ in range(3):
        r = canvas.get_renderer()
        bb = Bbox.union([a.get_tightbbox(r) for a in mfig.axes if a.get_visible()])
        sx = (W - 2 * pad) / max(bb.width, 1.0)
        sy = (H - 2 * pad) / max(bb.height, 1.0)
        if abs(sx - 1) < 0.002 and abs(sy - 1) < 0.002 and bb.x0 >= pad - 0.5 and bb.y0 >= pad - 0.5:
            break
        for a in mfig.axes:
            p = a.get_position()
            x0 = (pad + (p.x0 * W - bb.x0) * sx) / W
            y0 = (pad + (p.y0 * H - bb.y0) * sy) / H
            a.set_position([x0, y0, p.width * sx, p.height * sy])
    return mfig


def figure_bytes(fig, fmt: str, width_mm: float, height_mm: float, font_pt: float = 8.0) -> bytes:
    """PDF or SVG bytes of the figure at the given size."""
    mfig = _fit_margins(to_matplotlib(fig, width_mm, height_mm, font_pt))
    buf = io.BytesIO()
    mfig.savefig(buf, format=fmt, dpi=300)
    return buf.getvalue()
