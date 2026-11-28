import type { ReactNode } from "react";
import { Card } from "./Card";
import { Icon } from "./Icon";

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-center gap-4 p-6 text-sm text-muted"
    >
      <span className="scanline" aria-hidden="true" />
      {label}
    </div>
  );
}

export function ErrorBox({ error, action }: { error: string; action?: ReactNode }) {
  return (
    <Card className="flex gap-4 border-bad/40 bg-bad/[0.07]" role="alert">
      <Icon name="alert" size={20} className="mt-0.5 shrink-0 text-bad" />
      <div>
        <p className="font-medium text-bad">Something went wrong</p>
        <p className="mt-1 text-sm">{error}</p>
        {action && <div className="mt-3">{action}</div>}
      </div>
    </Card>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <Card className="flex flex-col items-center py-12 text-center">
      <span className="grid h-12 w-12 place-items-center rounded-2xl bg-surface-2 text-muted">
        <Icon name="target" size={22} />
      </span>
      <p className="mt-4 font-heading text-lg">{title}</p>
      {children && <div className="mt-1.5 max-w-md text-sm text-muted">{children}</div>}
    </Card>
  );
}
