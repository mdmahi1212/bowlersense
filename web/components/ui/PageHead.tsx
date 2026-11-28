import type { ReactNode } from "react";

/** Page masthead: a mono eyebrow, a large title with the red ball rule, a one-line standfirst
 *  and the page's actions on the right. */
export function PageHead({
  kicker,
  title,
  deck,
  aside,
}: {
  kicker?: ReactNode;
  title: ReactNode;
  deck?: ReactNode;
  aside?: ReactNode;
}) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-6 pb-8 pt-6">
      <div className="min-w-0 max-w-3xl">
        {kicker && <p className="eyebrow rise mb-3">{kicker}</p>}
        <h1
          className="rise font-heading text-[44px] uppercase leading-[0.98] md:text-[58px]"
          style={{ "--i": 1 } as React.CSSProperties}
        >
          {title}
        </h1>
        <span className="rule-bar mt-4" aria-hidden="true" />
        {deck && (
          <p
            className="rise mt-4 text-[15.5px] leading-relaxed text-muted"
            style={{ "--i": 2 } as React.CSSProperties}
          >
            {deck}
          </p>
        )}
      </div>
      {aside && (
        <div
          className="rise flex flex-wrap items-center gap-3 text-sm"
          style={{ "--i": 3 } as React.CSSProperties}
        >
          {aside}
        </div>
      )}
    </header>
  );
}
