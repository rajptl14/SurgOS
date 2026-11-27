import { useMemo, useRef, useState } from "react";
import { CATEGORY_COLORS, fmt } from "../lib/util";

export type Series = { name: string; color: string; y: (number | null)[]; lo?: (number | null)[]; hi?: (number | null)[]; dashed?: boolean; x0?: number };

type Box = { w: number; h: number; ml: number; mr: number; mt: number; mb: number };

function niceTicks(min: number, max: number, n = 5): number[] {
  if (!isFinite(min) || !isFinite(max)) return [];
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const span = max - min;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = (n * step0) / span;
  const step = step0 * (err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1);
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-12; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

function path(xs: number[], ys: (number | null)[], sx: (x: number) => number, sy: (y: number) => number) {
  let d = "";
  let pen = false;
  ys.forEach((y, i) => {
    if (y === null || y === undefined || !isFinite(y)) {
      pen = false;
      return;
    }
    d += `${pen ? "L" : "M"}${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`;
    pen = true;
  });
  return d;
}

function band(xs: number[], lo: (number | null)[], hi: (number | null)[], sx: (x: number) => number, sy: (y: number) => number) {
  const segs: string[] = [];
  let cur: number[] = [];
  const flush = () => {
    if (cur.length > 1) {
      const top = cur.map((i) => `${sx(xs[i]).toFixed(1)},${sy(hi[i] as number).toFixed(1)}`);
      const bot = cur
        .slice()
        .reverse()
        .map((i) => `${sx(xs[i]).toFixed(1)},${sy(lo[i] as number).toFixed(1)}`);
      segs.push(`M${top.join("L")}L${bot.join("L")}Z`);
    }
    cur = [];
  };
  xs.forEach((_, i) => {
    if (lo[i] === null || hi[i] === null || lo[i] === undefined || hi[i] === undefined) flush();
    else cur.push(i);
  });
  flush();
  return segs.join(" ");
}

export function LineChart(props: {
  series: Series[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  cursor?: number | null;
  onPick?: (x: number) => void;
  vlines?: number[];
  markers?: { x0: number; x1: number; color: string; label?: string }[];
  yDomain?: [number, number];
  title?: string;
  emptyText?: string;
}) {
  const { series, height = 220, xLabel, yLabel, cursor, onPick, vlines = [], markers = [] } = props;
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const box: Box = { w: 640, h: height, ml: 60, mr: 14, mt: 12, mb: 36 };
  const all = series.flatMap((s) => s.y.map((y, i) => ({ x: (s.x0 ?? 0) + i, y, lo: s.lo?.[i], hi: s.hi?.[i] })));
  const valid = all.filter((p) => p.y !== null && p.y !== undefined && isFinite(p.y as number));
  if (!valid.length) return <div className="chart-empty">{props.emptyText || "No data available"}</div>;
  const xmin = Math.min(...all.map((p) => p.x));
  const xmax = Math.max(...all.map((p) => p.x));
  const ys = valid.flatMap((p) => [p.y as number, ...(p.lo != null ? [p.lo] : []), ...(p.hi != null ? [p.hi] : [])]);
  let [ymin, ymax] = props.yDomain || [Math.min(...ys), Math.max(...ys)];
  if (!props.yDomain) {
    const pad = (ymax - ymin || Math.abs(ymax) || 1) * 0.08;
    ymin -= pad;
    ymax += pad;
  }
  const sx = (x: number) => box.ml + ((x - xmin) / (xmax - xmin || 1)) * (box.w - box.ml - box.mr);
  const sy = (y: number) => box.mt + (1 - (y - ymin) / (ymax - ymin || 1)) * (box.h - box.mt - box.mb);
  const xt = niceTicks(xmin, xmax, 8).filter((t) => Number.isInteger(t));
  const yt = niceTicks(ymin, ymax, 5);
  const toX = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    const px = ((clientX - r.left) / r.width) * box.w;
    return Math.round(xmin + ((px - box.ml) / (box.w - box.ml - box.mr)) * (xmax - xmin));
  };
  const hx = hover !== null ? Math.max(xmin, Math.min(xmax, hover)) : null;
  return (
    <div className="chart">
      {props.title && <div className="chart-title">{props.title}</div>}
      <svg
        ref={ref}
        viewBox={`0 0 ${box.w} ${box.h}`}
        className="chart-svg"
        onMouseMove={(e) => setHover(toX(e.clientX))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => onPick?.(toX(e.clientX))}
        style={{ cursor: onPick ? "crosshair" : "default" }}
        role="img"
        aria-label={props.title || yLabel || "line chart"}
      >
        {markers.map((m, i) => (
          <rect key={i} x={sx(m.x0) - 2} width={Math.max(4, sx(m.x1) - sx(m.x0) + 4)} y={box.mt} height={box.h - box.mt - box.mb} fill={m.color} opacity={0.14}>
            <title>{m.label}</title>
          </rect>
        ))}
        {yt.map((t) => (
          <g key={t}>
            <line x1={box.ml} x2={box.w - box.mr} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={box.ml - 6} y={sy(t) + 3} className="tick" textAnchor="end">
              {fmt(t, 3)}
            </text>
          </g>
        ))}
        {xt.map((t) => (
          <text key={t} x={sx(t)} y={box.h - box.mb + 14} className="tick" textAnchor="middle">
            {t}
          </text>
        ))}
        {vlines.filter((v) => v >= xmin && v <= xmax).map((v) => (
          <line key={v} x1={sx(v)} x2={sx(v)} y1={box.mt} y2={box.h - box.mb} className="vline" />
        ))}
        {series.map((s) => {
          const xs = s.y.map((_, i) => (s.x0 ?? 0) + i);
          return (
            <g key={s.name}>
              {s.lo && s.hi && <path d={band(xs, s.lo, s.hi, sx, sy)} fill={s.color} opacity={0.15} />}
              <path d={path(xs, s.y, sx, sy)} fill="none" stroke={s.color} strokeWidth={1.7} strokeDasharray={s.dashed ? "4 3" : undefined} />
            </g>
          );
        })}
        {cursor !== null && cursor !== undefined && cursor >= xmin && cursor <= xmax && <line x1={sx(cursor)} x2={sx(cursor)} y1={box.mt} y2={box.h - box.mb} className="cursor" />}
        {hx !== null && <line x1={sx(hx)} x2={sx(hx)} y1={box.mt} y2={box.h - box.mb} className="hoverline" />}
        <line x1={box.ml} x2={box.w - box.mr} y1={box.h - box.mb} y2={box.h - box.mb} className="axis" />
        {xLabel && (
          <text x={(box.ml + box.w - box.mr) / 2} y={box.h - 4} className="axis-label" textAnchor="middle">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text x={10} y={(box.mt + box.h - box.mb) / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 10 ${(box.mt + box.h - box.mb) / 2})`}>
            {yLabel}
          </text>
        )}
      </svg>
      <div className="legend">
        {series.map((s) => {
          const v = hx !== null ? s.y[hx - (s.x0 ?? 0)] : null;
          return (
            <span key={s.name} className="legend-item">
              <i style={{ background: s.color }} />
              {s.name}
              {hx !== null && <b className="mono"> {fmt(v ?? null)}</b>}
            </span>
          );
        })}
        {hx !== null && <span className="legend-item muted mono">x={hx}</span>}
      </div>
    </div>
  );
}

export function BarCI(props: { items: { label: string; est: number | null; lo?: number | null; hi?: number | null; color: string; note?: string }[]; height?: number; ref0?: number; domain?: [number, number] }) {
  const { items, height = 160 } = props;
  const box = { w: 360, h: height, ml: 46, mr: 8, mt: 10, mb: 40 };
  const vals = items.flatMap((i) => [i.est, i.lo, i.hi]).filter((v): v is number => v !== null && v !== undefined && isFinite(v));
  if (!vals.length) return <div className="chart-empty">No available values</div>;
  let [lo, hi] = props.domain || [Math.min(0, ...vals), Math.max(0, ...vals)];
  if (!props.domain) {
    const pad = (hi - lo || 1) * 0.1;
    hi += pad;
    lo = lo < 0 ? lo - pad : lo;
  }
  const sy = (y: number) => box.mt + (1 - (y - lo) / (hi - lo || 1)) * (box.h - box.mt - box.mb);
  const bw = (box.w - box.ml - box.mr) / items.length;
  const zero = props.ref0 ?? 0;
  return (
    <svg viewBox={`0 0 ${box.w} ${box.h}`} className="chart-svg">
      {niceTicks(lo, hi, 4).map((t) => (
        <g key={t}>
          <line x1={box.ml} x2={box.w - box.mr} y1={sy(t)} y2={sy(t)} className="grid" />
          <text x={box.ml - 5} y={sy(t) + 3} className="tick" textAnchor="end">
            {fmt(t, 2)}
          </text>
        </g>
      ))}
      <line x1={box.ml} x2={box.w - box.mr} y1={sy(zero)} y2={sy(zero)} className="axis" />
      {items.map((it, i) => {
        const cx = box.ml + bw * (i + 0.5);
        if (it.est === null || it.est === undefined) {
          return (
            <text key={i} x={cx} y={sy(zero) - 4} className="tick" textAnchor="middle">
              n/a
              <title>{it.note || "unavailable"}</title>
            </text>
          );
        }
        const y0 = sy(Math.min(zero, it.est));
        const y1 = sy(Math.max(zero, it.est));
        return (
          <g key={i}>
            <rect x={cx - bw * 0.3} width={bw * 0.6} y={y1} height={Math.max(1, y0 - y1)} fill={it.color} opacity={0.85}>
              <title>{`${it.label}: ${fmt(it.est)}${it.lo != null ? ` [${fmt(it.lo)}, ${fmt(it.hi)}]` : ""}`}</title>
            </rect>
            {it.lo != null && it.hi != null && (
              <g stroke="#1d2430" strokeWidth={1}>
                <line x1={cx} x2={cx} y1={sy(it.lo)} y2={sy(it.hi)} />
                <line x1={cx - 4} x2={cx + 4} y1={sy(it.lo)} y2={sy(it.lo)} />
                <line x1={cx - 4} x2={cx + 4} y1={sy(it.hi)} y2={sy(it.hi)} />
              </g>
            )}
            <text x={cx} y={box.h - box.mb + 13} className="tick" textAnchor="middle">
              {it.label.length > 14 ? it.label.slice(0, 13) + "…" : it.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function HBar(props: { items: { label: string; value: number; color?: string; sub?: string }[]; max?: number }) {
  const max = props.max ?? Math.max(1, ...props.items.map((i) => i.value));
  return (
    <div className="hbar">
      {props.items.map((it) => (
        <div key={it.label} className="hbar-row">
          <span className="hbar-label">{it.label}</span>
          <span className="hbar-track">
            <span className="hbar-fill" style={{ width: `${(100 * it.value) / max}%`, background: it.color || "#2f5d8a" }} />
          </span>
          <span className="hbar-val mono">
            {it.value}
            {it.sub && <span className="muted"> {it.sub}</span>}
          </span>
        </div>
      ))}
    </div>
  );
}

/** Frame timeline with failure markers and chunk boundaries; click/drag to seek. */
export function Timeline(props: { frames: number; t: number; onSeek: (t: number) => void; detections: { frame_start: number; frame_end: number; category: string; detection_id: string; context?: string }[]; labels?: { frame_start: number; frame_end: number; category: string }[]; chunk?: number; selected?: string | null; onSelect?: (id: string) => void }) {
  const { frames, t, onSeek, detections, labels = [], chunk = 12 } = props;
  const ref = useRef<HTMLDivElement>(null);
  const pct = (f: number) => `${(100 * f) / Math.max(1, frames - 1)}%`;
  const seek = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    onSeek(Math.max(0, Math.min(frames - 1, Math.round(((clientX - r.left) / r.width) * (frames - 1)))));
  };
  const lanes = useMemo(() => {
    const cats = Array.from(new Set(detections.map((d) => d.category)));
    return cats;
  }, [detections]);
  return (
    <div className="timeline">
      <div
        className="timeline-track"
        ref={ref}
        onMouseDown={(e) => {
          seek(e.clientX);
          const mv = (ev: MouseEvent) => seek(ev.clientX);
          const up = () => {
            window.removeEventListener("mousemove", mv);
            window.removeEventListener("mouseup", up);
          };
          window.addEventListener("mousemove", mv);
          window.addEventListener("mouseup", up);
        }}
      >
        {Array.from({ length: Math.floor((frames - 2) / chunk) }, (_, i) => 1 + chunk * (i + 1)).map((b) => (
          <span key={b} className="tl-chunk" style={{ left: pct(b - 0.5) }} title={`chunk boundary before frame ${b}`} />
        ))}
        <span className="tl-cond" style={{ width: pct(0.5) }} title="frame 0: conditioning frame" />
        <span className="tl-cursor" style={{ left: pct(t) }} />
      </div>
      <div className="tl-lanes">
        {lanes.map((c) => (
          <div key={c} className="tl-lane">
            <span className="tl-lane-label">{c.replace(/_/g, " ")}</span>
            <div className="tl-lane-track">
              {detections
                .filter((d) => d.category === c)
                .map((d) => (
                  <button
                    key={d.detection_id}
                    className={`tl-mark ${props.selected === d.detection_id ? "sel" : ""}`}
                    style={{ left: pct(d.frame_start), width: `max(6px, ${pct(d.frame_end - d.frame_start)})`, background: CATEGORY_COLORS[c] || "#555" }}
                    title={`${c} frames ${d.frame_start}-${d.frame_end}${d.context && d.context !== "prediction" ? ` (${d.context})` : ""}`}
                    onClick={() => {
                      onSeek(d.frame_start);
                      props.onSelect?.(d.detection_id);
                    }}
                  />
                ))}
            </div>
          </div>
        ))}
        {labels.length > 0 && (
          <div className="tl-lane">
            <span className="tl-lane-label">reference labels</span>
            <div className="tl-lane-track">
              {labels.map((l, i) => (
                <span key={i} className="tl-label" style={{ left: pct(l.frame_start), width: `max(6px, ${pct(l.frame_end - l.frame_start)})` }} title={`label: ${l.category} ${l.frame_start}-${l.frame_end}`} />
              ))}
            </div>
          </div>
        )}
        {!lanes.length && <div className="muted small">No candidate failures detected for this sample.</div>}
      </div>
    </div>
  );
}

/** Heatmap of an (N x D) action matrix. Columns = timesteps, rows = dims grouped by channel. */
export function ActionHeatmap(props: { values: number[][]; groups: { name: string; start: number; end: number; kind: string }[]; nativeDim: number | null; cursor?: number; onPick?: (k: number) => void; title?: string; fixedScale?: number }) {
  const { values, groups } = props;
  const N = values.length;
  const D = props.nativeDim ?? 44;
  const rows = Math.min(D, 44);
  const cell = { w: Math.max(4, Math.min(14, 640 / Math.max(1, N))), h: 10 };
  const ml = 200;
  const W = ml + N * cell.w + 8;
  const H = rows * cell.h + 24;
  const colStats = useMemo(() => {
    const out: [number, number, boolean][] = [];
    for (let d = 0; d < rows; d++) {
      const col = values.map((r) => r[d]).filter((v) => isFinite(v));
      const a = Math.max(1e-12, ...col.map((v) => Math.abs(v)));
      const constant = col.length > 0 && Math.max(...col) - Math.min(...col) < 1e-12;
      out.push([-a, a, constant]);
    }
    return out;
  }, [values, rows]);
  const color = (v: number, d: number) => {
    if (colStats[d][2]) return "#e4e7ec"; // constant channel (e.g. identity rot6d, padding): neutral
    const a = props.fixedScale ?? colStats[d][1];
    const z = Math.max(-1, Math.min(1, v / a));
    const r = z > 0 ? 255 : Math.round(255 * (1 + z));
    const b = z < 0 ? 255 : Math.round(255 * (1 - z));
    const g = Math.round(255 * (1 - Math.abs(z)));
    return `rgb(${Math.round(r * 0.85 + 30)},${Math.round(g * 0.85 + 30)},${Math.round(b * 0.85 + 30)})`;
  };
  return (
    <div className="chart">
      {props.title && <div className="chart-title">{props.title}</div>}
      <div style={{ overflowX: "auto" }}>
        <svg width={W} height={H} className="heat">
          {groups
            .filter((g) => g.start < rows)
            .map((g) => (
              <g key={g.name}>
                <text x={ml - 6} y={g.start * cell.h + ((Math.min(g.end, rows) - g.start) * cell.h) / 2 + 3.5} className="tick" textAnchor="end" style={{ fontSize: 9 }}>
                  {g.name}
                  {g.end - g.start > 1 ? ` [${g.start}-${g.end - 1}]` : ` [${g.start}]`}
                </text>
                <line x1={ml - 3} x2={ml + N * cell.w} y1={g.start * cell.h} y2={g.start * cell.h} stroke="#fff" strokeWidth={1} />
              </g>
            ))}
          {values.map((r, k) =>
            r.slice(0, rows).map((v, d) => (
              <rect key={`${k}-${d}`} x={ml + k * cell.w} y={d * cell.h} width={cell.w} height={cell.h} fill={color(v, d)} onClick={() => props.onPick?.(k)}>
                <title>{`step ${k}, dim ${d}: ${v}`}</title>
              </rect>
            )),
          )}
          {Array.from({ length: Math.floor(N / 12) }, (_, i) => (i + 1) * 12).map((b) => (
            <line key={b} x1={ml + b * cell.w} x2={ml + b * cell.w} y1={0} y2={rows * cell.h} stroke="#1d2430" strokeWidth={1} strokeDasharray="2 2" />
          ))}
          {props.cursor !== undefined && props.cursor >= 0 && props.cursor < N && <rect x={ml + props.cursor * cell.w} y={0} width={cell.w} height={rows * cell.h} fill="none" stroke="#111" strokeWidth={1.5} />}
          <text x={ml} y={rows * cell.h + 16} className="tick">
            {props.fixedScale ? `colour: z-score clipped to ±${props.fixedScale} (blue < 0 < red)` : "colour scaled per dimension (blue < 0 < red)"} · grey: constant channel · dashed: chunk boundaries
          </text>
        </svg>
      </div>
    </div>
  );
}

export function Scatter(props: { points: { x: number; y: number; color?: string }[]; xLabel: string; yLabel: string; diagonal?: boolean; size?: number }) {
  const s = props.size ?? 220;
  const box = { ml: 42, mb: 30, mt: 8, mr: 8 };
  const pts = props.points.filter((p) => isFinite(p.x) && isFinite(p.y));
  if (!pts.length) return <div className="chart-empty">No valid points</div>;
  const a = Math.max(1e-9, ...pts.flatMap((p) => [Math.abs(p.x), Math.abs(p.y)])) * 1.1;
  const sx = (x: number) => box.ml + ((x + a) / (2 * a)) * (s - box.ml - box.mr);
  const sy = (y: number) => box.mt + (1 - (y + a) / (2 * a)) * (s - box.mt - box.mb);
  return (
    <svg viewBox={`0 0 ${s} ${s}`} className="chart-svg" style={{ maxWidth: s * 1.4 }}>
      <line x1={sx(-a)} x2={sx(a)} y1={sy(0)} y2={sy(0)} className="grid" />
      <line x1={sx(0)} x2={sx(0)} y1={sy(-a)} y2={sy(a)} className="grid" />
      {props.diagonal && <line x1={sx(-a)} x2={sx(a)} y1={sy(-a)} y2={sy(a)} stroke="#999" strokeDasharray="3 3" />}
      {pts.map((p, i) => (
        <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={2.4} fill={p.color || "#2f5d8a"} opacity={0.75} />
      ))}
      <text x={(s + box.ml) / 2} y={s - 6} className="axis-label" textAnchor="middle">
        {props.xLabel}
      </text>
      <text x={10} y={s / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 10 ${s / 2})`}>
        {props.yLabel}
      </text>
      <text x={sx(a)} y={sy(0) - 3} className="tick" textAnchor="end">
        {fmt(a, 2)}
      </text>
    </svg>
  );
}
