"use client";

import { useState } from "react";
import type { RuleResult } from "@/lib/types";
import { cn } from "@/lib/utils";

const OUTCOME: Record<RuleResult["result"], [string, string]> = {
  LEGAL: ["Legal", "text-good"],
  ILLEGAL: ["Illegal", "text-bad"],
  POSSIBLE_VIOLATION: ["Possible violation", "text-warn"],
  INCONCLUSIVE: ["Inconclusive", "text-muted"],
  NOT_DETECTABLE: ["Not detectable", "text-muted"],
};

/** The bowling-rules engine's outcomes: one row per Law, expandable to its evidence. */
export function RulesTable({
  rules,
  onJump,
  clipStart = 0,
}: {
  rules: RuleResult[];
  onJump?: (clipFrame: number) => void;
  clipStart?: number;
}) {
  const [open, setOpen] = useState<string | null>(null);
  if (rules.length === 0) return <p className="text-sm text-muted">No rules evaluated.</p>;
  return (
    <div className="divide-y divide-border border-y border-border" data-testid="rules-table">
      {rules.map((r) => {
        const [word, cls] = OUTCOME[r.result];
        const expanded = open === r.rule_id;
        return (
          <div key={r.rule_id} className="py-3">
            <button
              type="button"
              onClick={() => setOpen(expanded ? null : r.rule_id)}
              aria-expanded={expanded}
              className="grid w-full grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-4 text-left"
            >
              <span>
                <span className="font-medium">{r.name}</span>
                <span className="ml-2 text-xs text-muted">{r.law}</span>
              </span>
              <span className="tabular text-sm text-muted">
                {r.measurement != null
                  ? `${r.measurement}${r.unit === "deg" ? "°" : ` ${r.unit}`}`
                  : ""}
                {r.threshold != null && r.measurement != null
                  ? ` / ${r.threshold}${r.unit === "deg" ? "°" : ""}`
                  : ""}
              </span>
              <span className={cn("text-sm font-semibold", cls)}>{word}</span>
            </button>
            {expanded && (
              <div className="mt-2 space-y-1.5 text-sm">
                <p>{r.reason}</p>
                {r.evidence.map((e) => (
                  <p key={e} className="text-muted">
                    · {e}
                  </p>
                ))}
                <p className="text-xs text-muted">
                  Reliability: {r.reliability} · confidence {r.confidence} · rule set{" "}
                  {r.rule_version}
                </p>
                {onJump && r.frames.length > 0 && (
                  <div className="flex flex-wrap gap-3 text-xs">
                    {r.frames.map((f, i) => (
                      <button
                        key={f}
                        type="button"
                        onClick={() => onJump(f - clipStart)}
                        className="text-accent hover:underline"
                      >
                        Frame {f} ({r.timestamps_s[i]?.toFixed(3)} s) →
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
