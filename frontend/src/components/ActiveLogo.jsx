const LOGO_PIXELS = [
  // 5x5 pixel-block "D" matrix with active pulse groups
  { x: 0, y: 0, group: 1 },
  { x: 1, y: 0, group: 2 },
  { x: 2, y: 0, group: 3 },
  { x: 3, y: 0, group: 4 },
  { x: 0, y: 1, group: 2 },
  { x: 1, y: 1, group: 5 },
  { x: 4, y: 1, group: 3 },
  { x: 0, y: 2, group: 3 },
  { x: 1, y: 2, group: 4 },
  { x: 4, y: 2, group: 1 },
  { x: 0, y: 3, group: 4 },
  { x: 1, y: 3, group: 5 },
  { x: 4, y: 3, group: 2 },
  { x: 0, y: 4, group: 1 },
  { x: 1, y: 4, group: 2 },
  { x: 2, y: 4, group: 3 },
  { x: 3, y: 4, group: 4 },
];

/**
 * Animated orange pixel-block mark for DigitAI, inspired by the UnoRouter logo.
 */
export default function ActiveLogo() {
  return (
    <span className="digitai-logo-mark" aria-hidden="true">
      <svg
        width="20"
        height="20"
        viewBox="0 0 20 20"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        shapeRendering="crispEdges"
      >
        {LOGO_PIXELS.map(({ x, y, group }) => (
          <rect
            key={`${x}-${y}`}
            x={x * 4}
            y={y * 4}
            width="3.2"
            height="3.2"
            className={`logo-pixel logo-pixel-g${group}`}
          />
        ))}
      </svg>
    </span>
  );
}
