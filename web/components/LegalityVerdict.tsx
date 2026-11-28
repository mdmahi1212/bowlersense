import type { LegalityResult } from "@/lib/types";
import { cn } from "@/lib/utils";

type Verdict = LegalityResult["verdict"];

/** The four ICC-screening outcomes: elbow extension between arm-horizontal and release
 *  within the 15 deg limit, above it, inconclusive (measured but unreliable or straddling the
 *  limit), or not measurable from this video. */
export const VERDICT_STYLE: Record<Verdict, { word: string; cls: string }> = {
  legal: { word: "WITHIN LIMIT", cls: "border-good/40 bg-good/10 text-good" },
  not_legal: { word: "ABOVE LIMIT", cls: "border-bad/40 bg-bad/10 text-bad" },
  cannot_judge: { word: "INCONCLUSIVE", cls: "border-border bg-surface-2 text-muted" },
};
export const NOT_MEASURABLE = "NOT MEASURABLE";

/** The word for one result: ``cannot_judge`` is "not measurable" when nothing was measured. */
export function verdictWord(verdict: Verdict, measured = true): string {
  return verdict === "cannot_judge" && !measured ? NOT_MEASURABLE : VERDICT_STYLE[verdict].word;
}

/** One verdict for a session: above the limit if any delivery is (one illegal ball is never
 *  averaged away), else within it if any delivery was judged, else inconclusive. */
export function sessionVerdict(verdicts: Verdict[]): Verdict {
  if (verdicts.includes("not_legal")) return "not_legal";
  if (verdicts.includes("legal")) return "legal";
  return "cannot_judge";
}

/** The verdict, always written out in words. ``lg`` is a serif headline; ``sm`` a dot + word.
 *  ``verified={false}`` adds "unverified": the verdict follows the angle, but the clip can't
 *  fully confirm it. */
export function VerdictWord({
  verdict,
  size = "lg",
  verified = true,
  measured = true,
}: {
  verdict: Verdict;
  size?: "lg" | "sm";
  verified?: boolean;
  measured?: boolean;
}) {
  const v = { ...VERDICT_STYLE[verdict], word: verdictWord(verdict, measured) };
  const colour =
    verdict === "legal" ? "text-good" : verdict === "not_legal" ? "text-bad" : "text-muted";
  if (size === "lg") {
    return (
      <span className="inline-flex items-baseline gap-3">
        <span
          data-testid="legality-verdict"
          className={cn(
            "font-display text-6xl leading-none lowercase first-letter:uppercase",
            colour,
          )}
        >
          {v.word}
        </span>
        {!verified && measured && verdict !== "cannot_judge" && (
          <span className="kicker !text-warn">Unverified</span>
        )}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-sm">
      <span
        className={cn(
          "h-1.5 w-1.5 rounded-full",
          verdict === "legal" ? "bg-good" : verdict === "not_legal" ? "bg-bad" : "bg-muted",
        )}
      />
      <span data-testid="legality-verdict" className={cn("font-medium", colour)}>
        {v.word}
      </span>
      {!verified && (
        <span
          className="text-xs text-warn"
          title="The verdict follows the measured angle, but this clip can't fully confirm it"
        >
          unverified
        </span>
      )}
    </span>
  );
}
