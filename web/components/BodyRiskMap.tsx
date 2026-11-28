import { fileUrl } from "@/lib/api";
import type { FramePose, InjuryRisk, Keypoint } from "@/lib/types";
import { bandOf, bandStyle } from "@/lib/utils";

const REGIONS = [
  ["lumbar", "Lower back"],
  ["knee", "Front knee"],
  ["shoulder", "Bowling shoulder"],
  ["side_strain", "Side (trunk)"],
] as const;

type Pt = { x: number; y: number };

const mid = (a?: Keypoint | null, b?: Keypoint | null): Pt | null =>
  a && b ? { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } : null;

/** Injury load on the bowler's own release frame: each risk region is ringed where the tracker
 *  actually found that joint, coloured and labelled by its score. Falls back to the list alone
 *  when there is no frame or skeleton. */
export function BodyRiskMap({
  injury,
  bowlingArm,
  image,
  pose,
  size,
}: {
  injury: InjuryRisk;
  bowlingArm: "right" | "left";
  image?: string | null;
  pose?: FramePose | null;
  size?: { width: number; height: number } | null;
}) {
  const score = (name: string) => injury.components.find((c) => c.name === name)?.score ?? null;
  const k = pose?.keypoints ?? {};
  const b = bowlingArm === "right" ? "r" : "l";
  const f = bowlingArm === "right" ? "l" : "r";
  const hips = mid(k.l_hip, k.r_hip);
  const shoulders = mid(k.l_shoulder, k.r_shoulder);
  const at: Record<string, Pt | null> = {
    shoulder: k[`${b}_shoulder`] ?? null,
    knee: k[`${f}_knee`] ?? null,
    lumbar: hips,
    side_strain: hips && shoulders ? mid(hips as Keypoint, shoulders as Keypoint) : null,
  };
  const scale = size ? Math.max(size.width, size.height) / 60 : 1;
  const showFrame = Boolean(image && pose && size);

  return (
    <div className="grid items-start gap-6 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      {showFrame && (
        <figure className="hud-frame overflow-hidden rounded-2xl border border-border bg-plate">
          <div className="relative">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={fileUrl(image!)}
              alt="The bowler at release, with the risk regions marked"
              className="block h-auto w-full"
            />
            <svg
              viewBox={`0 0 ${size!.width} ${size!.height}`}
              className="absolute inset-0 h-full w-full"
              aria-hidden="true"
            >
              {REGIONS.map(([name, label], i) => {
                const p = at[name];
                const s = score(name);
                if (!p || s === null) return null;
                const c = bandStyle[bandOf(s)].fill;
                return (
                  <g key={name} className="rise" style={{ "--i": i + 2 } as React.CSSProperties}>
                    <circle cx={p.x} cy={p.y} r={scale * 1.6} fill={c} fillOpacity={0.18} />
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={scale * 1.6}
                      fill="none"
                      stroke={c}
                      strokeWidth={scale * 0.3}
                    >
                      <animate
                        attributeName="r"
                        values={`${scale * 1.6};${scale * 2.3};${scale * 1.6}`}
                        dur="2.4s"
                        repeatCount="indefinite"
                      />
                    </circle>
                    <text
                      x={p.x + scale * 2.6}
                      y={p.y + scale * 0.5}
                      fontSize={scale * 1.9}
                      fontFamily="var(--font-mono)"
                      fill="#f2eee4"
                      stroke="#050807"
                      strokeWidth={scale * 0.5}
                      paintOrder="stroke"
                    >
                      {label} {s.toFixed(0)}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
          <figcaption className="border-t border-border px-4 py-2 font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
            Release frame · rings sit on the tracked joints
          </figcaption>
        </figure>
      )}
      <ul className="space-y-3 text-sm">
        {REGIONS.map(([name, label]) => {
          const s = score(name);
          const style = s === null ? null : bandStyle[bandOf(s)];
          return (
            <li key={name}>
              <div className="flex items-baseline justify-between gap-3">
                <span>{label}</span>
                {style ? (
                  <span className={style.text}>
                    <span className="tabular">{s!.toFixed(0)}</span>/100 · {style.label}
                  </span>
                ) : (
                  <span className="text-muted">not measured</span>
                )}
              </div>
              <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-2">
                {s !== null && (
                  <div
                    data-reveal
                    className="grow h-full rounded-full"
                    style={{ width: `${s}%`, background: style!.fill }}
                  />
                )}
              </div>
            </li>
          );
        })}
        <li className="pt-1 text-xs text-muted">{injury.disclaimer}</li>
      </ul>
    </div>
  );
}
