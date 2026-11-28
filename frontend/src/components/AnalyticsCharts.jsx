import { useState } from 'react';

const CHART_W = 500;
const CHART_H = 220;
const PAD = { top: 18, right: 20, bottom: 32, left: 48 };

function LineMetricChart({
  data,
  seriesA,
  seriesB,
  yMin,
  yMax,
  yTicks,
  formatY,
}) {
  const [hoverIdx, setHoverIdx] = useState(null);
  const innerW = CHART_W - PAD.left - PAD.right;
  const innerH = CHART_H - PAD.top - PAD.bottom;

  const getX = (idx) => {
    if (data.length <= 1) return PAD.left;
    return PAD.left + (idx / (data.length - 1)) * innerW;
  };

  const getY = (val) => {
    const clamped = Math.max(yMin, Math.min(yMax, val));
    const ratio = (clamped - yMin) / (yMax - yMin || 1);
    return PAD.top + innerH - ratio * innerH;
  };

  const buildPath = (key) =>
    data
      .map((pt, i) => `${i === 0 ? 'M' : 'L'}${getX(i).toFixed(1)} ${getY(pt[key]).toFixed(1)}`)
      .join(' ');

  const hovered = hoverIdx !== null ? data[hoverIdx] : null;

  return (
    <div className="chart-frame">
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ backgroundColor: seriesA.color }} />
          {seriesA.label}
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ backgroundColor: seriesB.color }} />
          {seriesB.label}
        </span>
        {hovered && (
          <span className="chart-hover-readout">
            EP {hovered.epoch}: {seriesA.short} {formatY(hovered[seriesA.key])} · {seriesB.short}{' '}
            {formatY(hovered[seriesB.key])}
          </span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${CHART_W} ${CHART_H}`}
        className="metric-svg"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal grid lines */}
        {yTicks.map((tick) => {
          const y = getY(tick);
          return (
            <g key={tick}>
              <line
                x1={PAD.left}
                y1={y}
                x2={CHART_W - PAD.right}
                y2={y}
                stroke="#1c1c20"
                strokeDasharray="2 3"
              />
              <text
                x={PAD.left - 8}
                y={y + 3}
                textAnchor="end"
                className="svg-axis-label"
              >
                {formatY(tick)}
              </text>
            </g>
          );
        })}

        {/* X-axis epoch labels */}
        {data.map((pt, idx) => {
          if (idx % 2 !== 0 && idx !== data.length - 1) return null;
          const x = getX(idx);
          return (
            <text
              key={pt.epoch}
              x={x}
              y={CHART_H - 10}
              textAnchor="middle"
              className="svg-axis-label"
            >
              E{pt.epoch}
            </text>
          );
        })}

        {/* Series paths */}
        <path
          d={buildPath(seriesA.key)}
          fill="none"
          stroke={seriesA.color}
          strokeWidth="2"
        />
        <path
          d={buildPath(seriesB.key)}
          fill="none"
          stroke={seriesB.color}
          strokeWidth="2"
        />

        {/* Hover crosshair */}
        {hoverIdx !== null && (
          <line
            x1={getX(hoverIdx)}
            y1={PAD.top}
            x2={getX(hoverIdx)}
            y2={CHART_H - PAD.bottom}
            stroke="#3f3f46"
            strokeWidth="1"
          />
        )}

        {/* Data points & hit zones */}
        {data.map((pt, idx) => {
          const cx = getX(idx);
          const cyA = getY(pt[seriesA.key]);
          const cyB = getY(pt[seriesB.key]);
          const active = hoverIdx === idx;
          return (
            <g key={pt.epoch}>
              <circle
                cx={cx}
                cy={cyA}
                r={active ? 4 : 2.5}
                fill={seriesA.color}
              />
              <circle
                cx={cx}
                cy={cyB}
                r={active ? 4 : 2.5}
                fill={seriesB.color}
              />
              <rect
                x={cx - innerW / (data.length * 2)}
                y={PAD.top}
                width={innerW / data.length}
                height={innerH}
                fill="transparent"
                onMouseEnter={() => setHoverIdx(idx)}
              />
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function AccuracyChart({ history }) {
  const vals = history.flatMap((d) => [d.train_acc, d.val_acc]);
  const minVal = Math.min(...vals, 0.9);
  const yMin = Math.max(0, Math.floor(minVal * 20) / 20);
  const yMax = 1.0;
  const step = (yMax - yMin) / 4;
  const yTicks = [0, 1, 2, 3, 4].map((i) => Number((yMin + step * i).toFixed(4)));

  return (
    <LineMetricChart
      data={history}
      seriesA={{ key: 'train_acc', label: 'TRAIN ACCURACY', short: 'TRN', color: '#22d3ee' }}
      seriesB={{ key: 'val_acc', label: 'VAL ACCURACY', short: 'VAL', color: '#ff4d1c' }}
      yMin={yMin}
      yMax={yMax}
      yTicks={yTicks}
      formatY={(v) => `${(v * 100).toFixed(1)}%`}
    />
  );
}

export function LossChart({ history }) {
  const vals = history.flatMap((d) => [d.train_loss, d.val_loss]);
  const maxVal = Math.max(...vals, 0.3);
  const yMax = Math.ceil(maxVal * 20) / 20;
  const step = yMax / 4;
  const yTicks = [0, 1, 2, 3, 4].map((i) => Number((step * i).toFixed(4)));

  return (
    <LineMetricChart
      data={history}
      seriesA={{ key: 'train_loss', label: 'TRAIN LOSS', short: 'TRN', color: '#22d3ee' }}
      seriesB={{ key: 'val_loss', label: 'VAL LOSS', short: 'VAL', color: '#ec4899' }}
      yMin={0}
      yMax={yMax}
      yTicks={yTicks}
      formatY={(v) => v.toFixed(3)}
    />
  );
}

export function ConfusionMatrixChart({ matrix }) {
  const [hoveredCell, setHoveredCell] = useState(null);

  const rowTotals = matrix.map((row) => row.reduce((a, b) => a + b, 0));

  function getCellStyle(r, c, count) {
    if (count === 0) {
      return { backgroundColor: '#09090b', color: '#3f3f46' };
    }
    if (r === c) {
      const ratio = rowTotals[r] > 0 ? count / rowTotals[r] : 1;
      const alpha = Math.max(0.35, Math.min(0.95, ratio));
      return {
        backgroundColor: `rgba(34, 211, 238, ${(alpha * 0.34).toFixed(2)})`,
        borderColor: 'rgba(34, 211, 238, 0.45)',
        color: '#ecfeff',
      };
    }
    const errAlpha = Math.min(0.85, 0.2 + count * 0.14);
    return {
      backgroundColor: `rgba(236, 72, 153, ${(errAlpha * 0.48).toFixed(2)})`,
      borderColor: 'rgba(236, 72, 153, 0.45)',
      color: '#fbcfe8',
    };
  }

  return (
    <div className="cm-wrapper">
      <div className="cm-readout">
        {hoveredCell ? (
          <span>
            TRUE <strong>{hoveredCell.row}</strong> → PRED{' '}
            <strong>{hoveredCell.col}</strong> : {hoveredCell.count} samples (
            {((hoveredCell.count / (rowTotals[hoveredCell.row] || 1)) * 100).toFixed(2)}%)
          </span>
        ) : (
          <span>Hover any cell to inspect true vs predicted counts (10,000 MNIST test images)</span>
        )}
      </div>

      <div className="cm-grid-scroll">
        <div className="cm-grid" role="grid" aria-label="10 by 10 confusion matrix">
          <div className="cm-corner">T\P</div>
          {matrix.map((_, col) => (
            <div key={`h-${col}`} className="cm-axis-col">
              {col}
            </div>
          ))}

          {matrix.map((row, r) => (
            <div key={`r-${r}`} className="cm-row-fragment">
              <div className="cm-axis-row">{r}</div>
              {row.map((count, c) => (
                <div
                  key={`${r}-${c}`}
                  className={`cm-cell ${r === c ? 'is-diag' : count > 0 ? 'is-err' : ''}`}
                  style={getCellStyle(r, c, count)}
                  onMouseEnter={() => setHoveredCell({ row: r, col: c, count })}
                  onMouseLeave={() => setHoveredCell(null)}
                >
                  {count}
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function ActivationHeatmapChart({ heatmaps }) {
  const [selectedDigit, setSelectedDigit] = useState(5);
  const [hoveredPixel, setHoveredPixel] = useState(null);

  const grid = heatmaps[selectedDigit] || heatmaps[0];

  function intensityColor(val) {
    if (val >= 0.78) return '#ff4d1c';
    if (val >= 0.52) return '#22d3ee';
    if (val >= 0.25) return '#0891b2';
    if (val >= 0.1) return '#86198f';
    return '#131318';
  }

  return (
    <div className="heatmap-wrapper">
      <div className="heatmap-toolbar">
        <div className="digit-tabs" role="tablist" aria-label="Select digit heatmap">
          {heatmaps.map((_, d) => (
            <button
              key={d}
              type="button"
              role="tab"
              aria-selected={selectedDigit === d}
              className={`digit-tab ${selectedDigit === d ? 'is-active' : ''}`}
              onClick={() => {
                setSelectedDigit(d);
                setHoveredPixel(null);
              }}
            >
              {d}
            </button>
          ))}
        </div>
        <span className="heatmap-readout">
          {hoveredPixel
            ? `(${hoveredPixel.x},${hoveredPixel.y}) · ACT ${hoveredPixel.val.toFixed(2)}`
            : `DIGIT ${selectedDigit} · CONV SALIENCY`}
        </span>
      </div>

      <div className="heatmap-body">
        <div className="heatmap-grid" aria-label={`Activation heatmap for digit ${selectedDigit}`}>
          {grid.map((row, y) =>
            row.map((val, x) => (
              <div
                key={`${x}-${y}`}
                className="heatmap-cell"
                style={{ backgroundColor: intensityColor(val) }}
                onMouseEnter={() => setHoveredPixel({ x, y, val })}
                onMouseLeave={() => setHoveredPixel(null)}
              />
            ))
          )}
        </div>

        <div className="heatmap-scale">
          <span className="scale-title">ACTIVATION SCALE</span>
          <div className="scale-items">
            <span className="scale-row">
              <i style={{ backgroundColor: '#ff4d1c' }} /> 0.78 – 1.00 (Peak)
            </span>
            <span className="scale-row">
              <i style={{ backgroundColor: '#22d3ee' }} /> 0.52 – 0.77 (Edge)
            </span>
            <span className="scale-row">
              <i style={{ backgroundColor: '#0891b2' }} /> 0.25 – 0.51 (Mid)
            </span>
            <span className="scale-row">
              <i style={{ backgroundColor: '#86198f' }} /> 0.10 – 0.24 (Low)
            </span>
            <span className="scale-row">
              <i style={{ backgroundColor: '#131318', border: '1px solid #27272a' }} /> &lt; 0.10 (Zero)
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
