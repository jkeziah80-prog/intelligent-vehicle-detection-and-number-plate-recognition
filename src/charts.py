"""Lightweight, pandas-free SVG chart and HTML table renderers for Streamlit."""

import html
import json
import math
from typing import Any, Dict, List, Sequence, Tuple

from src.config import CLASS_COLORS_HEX, VEHICLE_CLASSES


SERIES_ORDER: Tuple[str, ...] = ("Total", *VEHICLE_CLASSES)
SERIES_COLORS: Dict[str, str] = {
    "Total": "#38bdf8",
    **CLASS_COLORS_HEX,
}


def _nice_y_ticks(max_value: int, target_ticks: int = 5) -> Tuple[int, List[int]]:
    """Compute clean integer Y-axis ticks starting at 0."""
    if max_value <= 0:
        return 1, [0, 1]

    raw_step = max(1, math.ceil(max_value / target_ticks))
    # Round step up to a neat integer (1, 2, 5 * 10^k) when large.
    if raw_step > 5:
        magnitude = 10 ** int(math.floor(math.log10(raw_step)))
        residual = raw_step / magnitude
        if residual <= 1:
            step = magnitude
        elif residual <= 2:
            step = 2 * magnitude
        elif residual <= 5:
            step = 5 * magnitude
        else:
            step = 10 * magnitude
    else:
        step = raw_step

    y_max = int(math.ceil(max_value / step) * step)
    ticks = list(range(0, y_max + 1, step))
    if ticks[-1] != y_max:
        ticks.append(y_max)
    return y_max, ticks


def validate_chart_data(chart_data: Dict[str, Sequence[float | int]]) -> int:
    """Validate chart_data structure and return the number of aligned data points."""
    if not isinstance(chart_data, dict) or "Time (s)" not in chart_data:
        raise ValueError("chart_data must be a dictionary containing a 'Time (s)' series.")

    times = chart_data["Time (s)"]
    if not times:
        raise ValueError("chart_data contains no timestamps to plot.")

    lengths = [len(times)]
    for series_name in SERIES_ORDER:
        if series_name in chart_data:
            lengths.append(len(chart_data[series_name]))

    point_count = min(lengths)
    if point_count == 0:
        raise ValueError("chart_data contains an empty series.")
    return point_count


def build_vehicle_timeline_html(chart_data: Dict[str, Sequence[float | int]]) -> str:
    """Render an interactive, pandas-free SVG line chart of vehicle counts over time."""
    point_count = validate_chart_data(chart_data)

    times = [float(v) for v in chart_data["Time (s)"][:point_count]]
    active_series: List[str] = [name for name in SERIES_ORDER if name in chart_data]
    if not active_series:
        raise ValueError("chart_data has no vehicle count series to display.")

    series_values: Dict[str, List[int]] = {
        name: [max(0, int(v)) for v in chart_data[name][:point_count]]
        for name in active_series
    }

    # Downsample only if extremely long so the inline SVG stays fast in the browser.
    max_rendered_points = 600
    if point_count > max_rendered_points:
        step = point_count / max_rendered_points
        indices = sorted({min(point_count - 1, int(i * step)) for i in range(max_rendered_points)} | {point_count - 1})
        times = [times[idx] for idx in indices]
        series_values = {
            name: [vals[idx] for idx in indices]
            for name, vals in series_values.items()
        }
        point_count = len(times)

    width = 920
    height = 310
    pad_left = 54
    pad_right = 22
    pad_top = 18
    pad_bottom = 44
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    min_t = times[0]
    max_t = times[-1]
    t_span = max_t - min_t

    max_count = max(
        (max(vals) for vals in series_values.values() if vals),
        default=0,
    )
    y_max, y_ticks = _nice_y_ticks(max_count)

    def x_pos(t_val: float) -> float:
        if t_span <= 0:
            return pad_left + plot_w / 2.0
        return pad_left + ((t_val - min_t) / t_span) * plot_w

    def y_pos(count_val: int) -> float:
        return pad_top + plot_h - (count_val / y_max) * plot_h

    grid_elements: List[str] = []
    for tick in y_ticks:
        yp = y_pos(tick)
        grid_elements.append(
            f'<line x1="{pad_left}" y1="{yp:.1f}" x2="{width - pad_right}" y2="{yp:.1f}" '
            f'stroke="#1e293b" stroke-width="1" />'
        )
        grid_elements.append(
            f'<text x="{pad_left - 10}" y="{yp + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="11">{tick}</text>'
        )

    x_tick_count = min(6, max(2, point_count)) if t_span > 0 else 1
    for i in range(x_tick_count):
        if x_tick_count == 1:
            t_val = min_t
        else:
            t_val = min_t + (t_span * i) / (x_tick_count - 1)
        xp = x_pos(t_val)
        grid_elements.append(
            f'<line x1="{xp:.1f}" y1="{pad_top}" x2="{xp:.1f}" y2="{pad_top + plot_h}" '
            f'stroke="#172033" stroke-width="1" />'
        )
        grid_elements.append(
            f'<text x="{xp:.1f}" y="{pad_top + plot_h + 18}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{t_val:.1f}s</text>'
        )

    axis_lines = (
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="#334155" stroke-width="1.2" />'
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{width - pad_right}" y2="{pad_top + plot_h}" stroke="#334155" stroke-width="1.2" />'
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600">Time (s)</text>'
        f'<text x="16" y="{pad_top + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" '
        f'transform="rotate(-90 16 {pad_top + plot_h / 2:.1f})">Vehicles</text>'
    )

    line_elements: List[str] = []
    for name in active_series:
        color = SERIES_COLORS.get(name, "#cbd5e1")
        vals = series_values[name]
        stroke_w = "2.6" if name == "Total" else "2.0"
        dash_attr = "" if name == "Total" else 'stroke-opacity="0.92"'
        if point_count == 1:
            cx = x_pos(times[0])
            cy = y_pos(vals[0])
            line_elements.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}" />'
            )
        else:
            pts = " ".join(f"{x_pos(t):.1f},{y_pos(v):.1f}" for t, v in zip(times, vals))
            line_elements.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_w}" '
                f'stroke-linejoin="round" stroke-linecap="round" {dash_attr} points="{pts}" />'
            )

    legend_html = "".join(
        f'<span class="legend-item">'
        f'<span class="legend-swatch" style="background:{SERIES_COLORS.get(name, "#cbd5e1")};"></span>'
        f'{html.escape(name)}'
        f'</span>'
        for name in active_series
    )

    hover_points = [
        {
            "x": round(x_pos(times[idx]), 2),
            "t": round(times[idx], 2),
            "counts": {name: series_values[name][idx] for name in active_series},
        }
        for idx in range(point_count)
    ]
    hover_json = json.dumps(hover_points)
    colors_json = json.dumps(SERIES_COLORS)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; color: #f8fafc; }}
  .chart-card {{
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 12px 14px 10px 14px;
    position: relative;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 6px;
    font-size: 12px;
    color: #e2e8f0;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-weight: 600;
  }}
  .legend-swatch {{
    width: 11px;
    height: 11px;
    border-radius: 3px;
    display: inline-block;
  }}
  .svg-wrap {{
    position: relative;
    width: 100%;
  }}
  svg {{
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
  }}
  .tooltip {{
    position: absolute;
    pointer-events: none;
    display: none;
    background: rgba(15, 23, 42, 0.96);
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
    color: #f8fafc;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    min-width: 135px;
    z-index: 10;
  }}
  .tooltip-title {{
    font-weight: 700;
    margin-bottom: 4px;
    color: #38bdf8;
  }}
  .tooltip-row {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    line-height: 1.45;
  }}
</style>
</head>
<body>
  <div class="chart-card">
    <div class="legend">{legend_html}</div>
    <div class="svg-wrap" id="wrap">
      <svg id="chart" viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet">
        {''.join(grid_elements)}
        {axis_lines}
        {''.join(line_elements)}
        <line id="crosshair" x1="0" y1="{pad_top}" x2="0" y2="{pad_top + plot_h}" stroke="#64748b" stroke-width="1" stroke-dasharray="4 3" visibility="hidden" />
      </svg>
      <div class="tooltip" id="tooltip"></div>
    </div>
  </div>
  <script>
    (function() {{
      const points = {hover_json};
      const colors = {colors_json};
      const svg = document.getElementById("chart");
      const wrap = document.getElementById("wrap");
      const crosshair = document.getElementById("crosshair");
      const tooltip = document.getElementById("tooltip");
      if (!points.length) return;

      svg.addEventListener("mousemove", function(evt) {{
        const rect = svg.getBoundingClientRect();
        const svgX = ((evt.clientX - rect.left) / rect.width) * {width};
        let nearest = points[0];
        let bestDist = Math.abs(svgX - nearest.x);
        for (let i = 1; i < points.length; i++) {{
          const d = Math.abs(svgX - points[i].x);
          if (d < bestDist) {{
            bestDist = d;
            nearest = points[i];
          }}
        }}
        crosshair.setAttribute("x1", nearest.x);
        crosshair.setAttribute("x2", nearest.x);
        crosshair.setAttribute("visibility", "visible");

        let rowsHtml = '<div class="tooltip-title">Time: ' + nearest.t.toFixed(2) + ' s</div>';
        for (const [k, v] of Object.entries(nearest.counts)) {{
          const dotColor = colors[k] || "#cbd5e1";
          rowsHtml += '<div class="tooltip-row"><span><span style="color:' + dotColor + ';">&#9679;</span> ' + k + '</span><strong>' + v + '</strong></div>';
        }}
        tooltip.innerHTML = rowsHtml;
        tooltip.style.display = "block";

        const wrapRect = wrap.getBoundingClientRect();
        let left = evt.clientX - wrapRect.left + 14;
        if (left + 160 > wrapRect.width) {{
          left = Math.max(8, evt.clientX - wrapRect.left - 160);
        }}
        const top = Math.max(8, evt.clientY - wrapRect.top - 24);
        tooltip.style.left = left + "px";
        tooltip.style.top = top + "px";
      }});

      svg.addEventListener("mouseleave", function() {{
        crosshair.setAttribute("visibility", "hidden");
        tooltip.style.display = "none";
      }});
    }})();
  </script>
</body>
</html>
"""


def build_html_table(rows: List[Dict[str, Any]], max_height_px: int = 320) -> str:
    """Render a list of flat dictionaries as a clean, pandas-free HTML table."""
    if not rows:
        return ""

    columns = list(rows[0].keys())
    header_cells = "".join(f"<th>{html.escape(str(col))}</th>" for col in columns)

    body_rows: List[str] = []
    for row in rows:
        cells = "".join(
            f"<td>{html.escape(str(row.get(col, '')))}</td>" for col in columns
        )
        body_rows.append(f"<tr>{cells}</tr>")

    return f"""
    <div style="max-height:{max_height_px}px; overflow:auto; border:1px solid #1e293b; border-radius:10px; background:#0f172a;">
      <table style="width:100%; border-collapse:collapse; font-size:0.88rem; color:#e2e8f0;">
        <thead>
          <tr style="position:sticky; top:0; background:#1e293b; color:#f8fafc; text-align:left;">
            {header_cells}
          </tr>
        </thead>
        <tbody>
          {''.join(body_rows)}
        </tbody>
      </table>
    </div>
    <style>
      table th, table td {{
        padding: 0.52rem 0.75rem;
        border-bottom: 1px solid #1e293b;
        white-space: nowrap;
      }}
      table tbody tr:hover {{
        background-color: #172033;
      }}
    </style>
    """
