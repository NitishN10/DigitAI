// Character legend for pixel matrices:
// '.' = empty (outside shaped silhouette)
// 'c' = dim cyan background weave
// 'm' = dim magenta background weave
// 'C' = mid cyan pixel
// 'M' = mid magenta pixel
// 'B' = bright cyan digit stroke
// 'P' = bright magenta digit stroke
// 'W' = pale cyan/white pixel highlight

const COLOR_MAP = {
  c: '#134e61',
  m: '#621a4c',
  C: '#0891b2',
  M: '#be185d',
  B: '#22d3ee',
  P: '#ec4899',
  W: '#cffafe',
};

// Graphic 1: 24x12 rectangle — Pixelated handwritten digit "5" in cyan & magenta weave
const GRAPHIC_HANDWRITTEN = [
  'cmmccmmccBBBBBBBBmmccmmc',
  'mccmmccmBBBBBBBBBBcmmccm',
  'cmccmmccBBWBBmmmmcmccmmc',
  'mcmmccmcBBPcmccmmccmmccm',
  'cmmccmmcBBPBBBBPccmmccmm',
  'mccmmccmBBBBBBBBBBmmccmc',
  'cmccmmccmmmmcmmPBBcmccmm',
  'mcmmccmmccmmccmcBBPmmccm',
  'cmmccmmccmmccmmPBBcmmccm',
  'mccmmccBPmmccmMBBBcmccmc',
  'cmccmmccBBBBBBBBBccmmccm',
  'mcmmccmmcBBBBBBBmmccmmcc',
];

// Graphic 2: 24x4 strip — Digit represented as a pixel intensity grid / scanline slice
const GRAPHIC_PIXEL_GRID = [
  'mCMcBPWcCmcPBMcBWBcmMCmP',
  'cPBmWBWcMmCWBWcPMCcBWPmC',
  'MCmcPBMcBPcWBWmCBPcMmcBP',
  'cmMCcBPmWBcPMCcWBWcmmMCc',
];

// Graphic 3: 24x15 chamfered silhouette — Left noisy magenta handwritten "7" -> Right crisp cyan digital "7"
const GRAPHIC_TRANSFORM = [
  '...mmcmccmm..ccmmccmm...',
  '..mmPPPPPPmc.cBBBBBBBc..',
  '.cmPPmMMMPPm.cBBBBBBBBc.',
  '.mcPcmccmPPc.cmccmmBBBc.',
  '.cmccmcmPPPm.mccmmBBBc..',
  '.mccmcmPPPm..cmccBBBBc..',
  '..cmcmPPPcc..mccBBBBc...',
  '..mcmPPPm....cmBBBBc....',
  '..cmPPPm.....mcBBBc.....',
  '..mcPPmc.....cBBBc......',
  '.cmPPPm......cBBBc......',
  '.mcPPmc......cBBBc......',
  '..cmPPm......cBBBc......',
  '...mmPm......cBBc.......',
  '....mmm......ccc........',
];

const CELL_SIZE = 10;

function PixelMatrix({ rows, ariaLabel }) {
  const cols = rows[0].length;
  const width = cols * CELL_SIZE;
  const height = rows.length * CELL_SIZE;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="pixel-art-svg"
      role="img"
      aria-label={ariaLabel}
      shapeRendering="crispEdges"
    >
      {rows.map((row, y) =>
        row.split('').map((ch, x) => {
          if (ch === '.' || ch === ' ') return null;
          const color = COLOR_MAP[ch];
          if (!color) return null;

          const px = x * CELL_SIZE;
          const py = y * CELL_SIZE;
          const isHighlight = ch === 'B' || ch === 'P' || ch === 'W';

          return (
            <g key={`${x}-${y}`}>
              {/* Cross-stitch pixel glyph matching UnoRouter texture */}
              <path
                d={`M${px + 1.8} ${py + 1.8}L${px + 8.2} ${py + 8.2}M${px + 8.2} ${py + 1.8}L${px + 1.8} ${py + 8.2}`}
                stroke={color}
                strokeWidth={isHighlight ? 1.85 : 1.35}
                strokeLinecap="square"
              />
              {isHighlight && (
                <rect
                  x={px + 3.6}
                  y={py + 3.6}
                  width="2.8"
                  height="2.8"
                  fill={color}
                  opacity="0.85"
                />
              )}
            </g>
          );
        })
      )}
    </svg>
  );
}

export default function PixelArtwork() {
  return (
    <aside className="hero-artwork" aria-label="DigitAI pixel art visualisations">
      <div className="artwork-panel artwork-panel-top">
        <PixelMatrix
          rows={GRAPHIC_HANDWRITTEN}
          ariaLabel="Pixelated handwritten digit 5 in cyan and magenta"
        />
      </div>

      <div className="artwork-panel artwork-panel-mid">
        <PixelMatrix
          rows={GRAPHIC_PIXEL_GRID}
          ariaLabel="Digit represented as a cyan and magenta pixel grid"
        />
      </div>

      <div className="artwork-panel artwork-panel-bottom">
        <PixelMatrix
          rows={GRAPHIC_TRANSFORM}
          ariaLabel="Handwritten digit transforming into a clean digital number"
        />
      </div>
    </aside>
  );
}
