import type { HTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/utils";

/** A raised panel: soft glass surface, rounded corners, hairline border. */
export function Card({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("panel p-5", className)} {...props} />;
}

export function CardTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-4 flex items-baseline justify-between gap-2">
      <h2 className="font-heading text-lg">{children}</h2>
      {aside}
    </div>
  );
}
