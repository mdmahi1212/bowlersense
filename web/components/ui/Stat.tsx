import type { ReactNode } from "react";
import { CountUp } from "@/components/motion/CountUp";
import { cn } from "@/lib/utils";
import { Icon, type IconName } from "./Icon";

const TINTS = {
  lime: "bg-accent/[0.09] border-accent/20",
  red: "bg-signal/[0.09] border-signal/25",
  amber: "bg-warn/[0.09] border-warn/25",
  blue: "bg-data/[0.09] border-data/25",
  plain: "bg-surface/80 border-border",
} as const;

/** A tinted metric tile: label, a measured number that counts up once, and a sub-line.
 *  ``value`` null shows "—" (never a fake zero). */
export function StatTile({
  label,
  value,
  unit,
  sub,
  decimals = 0,
  tint = "plain",
  icon,
  i = 0,
}: {
  label: string;
  value: number | string | null | undefined;
  unit?: string;
  sub?: ReactNode;
  decimals?: number;
  tint?: keyof typeof TINTS;
  icon?: IconName;
  i?: number;
}) {
  return (
    <div
      className={cn("rise hover-raise rounded-2xl border p-4", TINTS[tint])}
      style={{ "--i": i } as React.CSSProperties}
    >
      <div className="flex items-center justify-between gap-2">
        <p className="text-[13px] text-muted">{label}</p>
        {icon && <Icon name={icon} size={16} className="text-muted" />}
      </div>
      <p className="mt-2 font-display text-[40px] leading-none">
        {value == null || value === "" ? (
          <span className="text-muted">—</span>
        ) : (
          <CountUp value={value} decimals={decimals} />
        )}
        {unit && value != null && <span className="ml-1 text-base text-muted">{unit}</span>}
      </p>
      {sub && <p className="mt-1.5 text-xs text-muted">{sub}</p>}
    </div>
  );
}

/** A small "i" that explains a term on hover or keyboard focus. */
export function InfoTip({ children, below }: { children: ReactNode; below?: boolean }) {
  return (
    <span
      className="tip inline-flex align-middle"
      tabIndex={0}
      data-tip={below ? "below" : undefined}
      aria-label="More information"
    >
      <Icon name="info" size={14} className="text-muted hover:text-foreground" />
      <span role="tooltip">{children}</span>
    </span>
  );
}

/** Expandable technical details, closed by default. */
export function Details({ summary, children }: { summary: ReactNode; children: ReactNode }) {
  return (
    <details className="group rounded-xl border border-border bg-surface/50 text-sm open:bg-surface/80">
      <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-3 text-muted hover:text-foreground">
        <Icon name="chevron" size={14} className="transition-transform group-open:rotate-90" />
        {summary}
      </summary>
      <div className="border-t border-border px-4 py-3">{children}</div>
    </details>
  );
}

/** Pill segmented control (tabs): one value of a few. */
export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: readonly (readonly [T, string])[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div
      role="tablist"
      aria-label={label}
      className="inline-flex rounded-full border border-border bg-surface/70 p-1"
    >
      {options.map(([k, l]) => (
        <button
          key={k}
          type="button"
          role="tab"
          aria-selected={value === k}
          onClick={() => onChange(k)}
          className={cn(
            "rounded-full px-3.5 py-1.5 text-sm transition-all duration-200",
            value === k
              ? "bg-surface-2 text-foreground shadow-sm"
              : "text-muted hover:text-foreground",
          )}
        >
          {l}
        </button>
      ))}
    </div>
  );
}
