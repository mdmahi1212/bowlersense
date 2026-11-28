import type { ReactNode } from "react";

/** Section heading: a mono step number, a title, a hint and optional actions. */
export function SectionHead({
  title,
  hint,
  aside,
  n,
}: {
  title: string;
  hint?: string;
  aside?: ReactNode;
  n?: string;
}) {
  return (
    <div data-reveal className="mb-5 flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
      <div>
        {n && <p className="eyebrow mb-1.5">{n} ·</p>}
        <h2 className="font-heading text-[24px] leading-tight">{title}</h2>
        {hint && <p className="mt-1 text-sm text-muted">{hint}</p>}
      </div>
      {aside}
    </div>
  );
}
