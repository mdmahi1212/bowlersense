/** Top-down filming plan drawn to scale (1 unit = 10 cm): the 20.12 m pitch, the creases, the
 *  bowler's run-up and a side-on camera 10 m from the bowling crease with its field of view. */
export function FilmingPlan({ className }: { className?: string }) {
  const stumpsX = 70; // bowler's stumps
  const far = stumpsX + 201.2; // batter's stumps, 20.12 m away
  const top = 95;
  const mid = top + 15.25; // pitch is 3.05 m wide
  const popping = stumpsX + 12.2; // popping crease 1.22 m in front of the stumps
  const cam: [number, number] = [popping, mid + 100]; // 10 m square of the crease
  return (
    <svg
      viewBox="0 56 320 182"
      className={className}
      role="img"
      aria-label="Filming plan: camera side-on, about 10 metres from the bowling crease, whole run-up and delivery stride in frame"
    >
      <defs>
        <linearGradient id="fov" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0" stopColor="var(--accent)" stopOpacity="0.28" />
          <stop offset="1" stopColor="var(--accent)" stopOpacity="0.02" />
        </linearGradient>
      </defs>
      {/* field of view: covers the last strides of the run-up through the follow-through */}
      <path
        d={`M${cam[0]} ${cam[1]} L${stumpsX - 42} ${top - 22} L${popping + 52} ${top - 22} Z`}
        fill="url(#fov)"
        stroke="var(--accent)"
        strokeOpacity="0.55"
        strokeDasharray="3 3"
        className="rise"
        style={{ "--i": 3 } as React.CSSProperties}
      />
      {/* pitch strip and creases */}
      <rect
        x={stumpsX - 6}
        y={top}
        width={far - stumpsX + 12}
        height={30.5}
        fill="var(--surface-2)"
        stroke="var(--border-strong)"
      />
      {[stumpsX, far].map((x) => (
        <line
          key={x}
          x1={x}
          y1={top - 6}
          x2={x}
          y2={top + 36.5}
          stroke="var(--muted)"
          strokeWidth={0.8}
        />
      ))}
      {[popping, far - 12.2].map((x) => (
        <line
          key={x}
          x1={x}
          y1={top - 10}
          x2={x}
          y2={top + 40.5}
          stroke="var(--foreground)"
          strokeWidth={1}
        />
      ))}
      {[stumpsX, far].map((x) => (
        <rect
          key={`s${x}`}
          x={x - 1}
          y={mid - 1.2}
          width={2}
          height={2.4}
          fill="var(--foreground)"
        />
      ))}
      {/* run-up and delivery stride */}
      <path
        d={`M8 ${mid - 4} L${popping + 4} ${mid - 4}`}
        stroke="var(--signal)"
        strokeWidth={1.4}
        strokeDasharray="4 4"
        fill="none"
      >
        <animate
          attributeName="stroke-dashoffset"
          from="16"
          to="0"
          dur="0.9s"
          repeatCount="indefinite"
        />
      </path>
      <circle cx={popping + 4} cy={mid - 4} r={2.6} fill="var(--signal)" />
      {/* camera */}
      <g transform={`translate(${cam[0]} ${cam[1]})`}>
        <rect x={-7} y={-4} width={14} height={9} rx={2} fill="var(--accent)" />
        <circle r={2.4} cy={0.5} fill="var(--on-accent)" />
      </g>
      {/* dimensions */}
      <g fontFamily="var(--font-mono)" fontSize="7" fill="var(--muted)">
        <line
          x1={cam[0] + 14}
          y1={mid}
          x2={cam[0] + 14}
          y2={cam[1]}
          stroke="var(--muted)"
          strokeWidth={0.6}
        />
        <text x={cam[0] + 18} y={(mid + cam[1]) / 2}>
          ≈10 m
        </text>
        <text x={stumpsX + 60} y={top + 46}>
          20.12 m pitch
        </text>
        <text x={8} y={mid - 9}>
          run-up →
        </text>
        <text x={cam[0] - 16} y={cam[1] + 16}>
          camera · tripod · 120+ fps
        </text>
        <text x={popping - 2} y={top - 13} fill="var(--foreground)">
          crease
        </text>
      </g>
    </svg>
  );
}
