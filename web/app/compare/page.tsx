"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { SyncCompare } from "@/components/studio/SyncCompare";
import { PageHead } from "@/components/ui/PageHead";
import { SectionHead } from "@/components/ui/SectionHead";
import { ErrorBox, Loading } from "@/components/ui/States";
import { api } from "@/lib/api";
import { loadSide } from "@/lib/side";
import type { MetricChange, SessionRecord } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";
import { cleanName, cn, fmtDate } from "@/lib/utils";

const STATUS: Record<MetricChange["status"], [string, string]> = {
  improved: ["Improved", "text-good"],
  declined: ["Declined", "text-bad"],
  unchanged: ["Unchanged (within noise)", "text-muted"],
  changed: ["Changed (neither way is better)", "text-foreground"],
  not_comparable: ["Not in both sessions", "text-muted"],
};

export default function ComparePage() {
  return (
    <Suspense fallback={<Loading />}>
      <Compare />
    </Suspense>
  );
}

/** Session against session, or against a standard session the coach chose. */
function Compare() {
  const q = useSearchParams();
  const router = useRouter();
  const mode = q.get("mode") === "standard" ? "standard" : "sessions";
  const a = q.get("a") ?? "";
  const b = q.get("b") ?? "";
  const list = useAsync(() => api.sessions(), []);
  const done = (list.data ?? []).filter((s) => s.status === "done");
  const standards = done.filter((s) => (s.options as { standard?: boolean } | null)?.standard);
  const cmp = useAsync(() => (a && b ? api.compare(a, b) : Promise.resolve(null)), [a, b]);
  const sides = useAsync(async () => {
    if (!a || !b) return null;
    const [sa, sb] = await Promise.all([api.session(a), api.session(b)]);
    const da = sa.delivery_ids[0];
    const db = sb.delivery_ids[0];
    if (!da || !db) return null;
    return Promise.all([loadSide(da), loadSide(db)]);
  }, [a, b]);
  const edges = useAsync(() => api.references().then((r) => r.edges), []);

  const set = (patch: Record<string, string>) => {
    const p = new URLSearchParams(q.toString());
    Object.entries(patch).forEach(([k, v]) => (v ? p.set(k, v) : p.delete(k)));
    router.replace(`/compare?${p.toString()}`);
  };
  const pick = (key: "a" | "b", options: SessionRecord[], label: string) => (
    <label className="block">
      <span className="kicker">{label}</span>
      <select
        value={key === "a" ? a : b}
        onChange={(e) => set({ [key]: e.target.value })}
        className="w-full border-b border-border-strong bg-transparent py-2 font-display text-xl outline-none"
        aria-label={label}
      >
        <option value="">Choose…</option>
        {options.map((s) => {
          const label2 = (s.options as { standard_label?: string } | null)?.standard_label;
          return (
            <option key={s.id} value={s.id}>
              {label2 ? `${label2} · ` : ""}
              {cleanName(s.original_name)} · {fmtDate(s.created_at)}
            </option>
          );
        })}
      </select>
    </label>
  );

  return (
    <div className="space-y-12">
      <PageHead
        kicker="Insight"
        title="Compare"
        deck="Two real sessions side by side, or a session against a standard you set. Every number is measured; small differences are reported as noise, not progress."
        aside={
          <Link href="/compare/reference" className="text-sm text-muted hover:text-foreground">
            Against a reference action →
          </Link>
        }
      />
      <div className="flex gap-6 border-b border-border-strong" role="tablist">
        {(
          [
            ["sessions", "Session vs session"],
            ["standard", "Session vs standard"],
          ] as const
        ).map(([k, l]) => (
          <button
            key={k}
            type="button"
            role="tab"
            aria-selected={mode === k}
            onClick={() => set({ mode: k, a: "" })}
            className={cn(
              "uline -mb-px pb-2 font-display text-lg",
              mode === k ? "text-foreground" : "text-muted hover:text-foreground",
            )}
          >
            {l}
          </button>
        ))}
      </div>
      {list.error && <ErrorBox error={list.error} />}
      <div className="grid gap-8 md:grid-cols-2">
        {mode === "standard" ? (
          standards.length === 0 ? (
            <p className="text-sm text-muted">
              No standard yet. Open a session and press <b>Mark as standard</b> (a coach reference
              or the athlete&apos;s best session).
            </p>
          ) : (
            pick("a", standards, "Standard (A)")
          )
        ) : (
          pick("a", done, "Session A (earlier)")
        )}
        {pick("b", done, "Session B")}
      </div>

      {a && b && (
        <>
          <section>
            <SectionHead
              n="01"
              title="Dual video studio"
              hint="Delivery 1 of each session, locked together at release"
            />
            {sides.error && <ErrorBox error={sides.error} />}
            {sides.data && edges.data ? (
              <SyncCompare a={sides.data[0]} b={sides.data[1]} edges={edges.data} />
            ) : (
              !sides.error && <Loading label="Loading both videos…" />
            )}
          </section>
          <section>
            <SectionHead n="02" title="Metric by metric" hint="B compared with A" />
            {cmp.error && <ErrorBox error={cmp.error} />}
            {cmp.data && (
              <table className="w-full text-sm" data-testid="compare-table">
                <thead>
                  <tr className="kicker border-b border-border-strong text-left">
                    <th className="py-2">Measure</th>
                    <th className="py-2 text-right">A</th>
                    <th className="py-2 text-right">B</th>
                    <th className="py-2 text-right">Change</th>
                    <th className="py-2 text-right">Verdict</th>
                  </tr>
                </thead>
                <tbody>
                  {cmp.data.metrics.map((m) => {
                    const [word, cls] = STATUS[m.status];
                    const u = m.unit === "deg" ? "°" : m.unit ? ` ${m.unit}` : "";
                    return (
                      <tr key={m.key} className="border-b border-border">
                        <td className="py-2.5">
                          {m.label}
                          <span className="ml-2 text-xs text-muted">
                            {m.direction === "none"
                              ? "no better direction"
                              : `${m.direction} is better`}{" "}
                            · noise ±{m.noise}
                          </span>
                        </td>
                        <td className="tabular py-2.5 text-right">
                          {m.a == null ? "—" : `${m.a}${u}`}
                        </td>
                        <td className="tabular py-2.5 text-right">
                          {m.b == null ? "—" : `${m.b}${u}`}
                        </td>
                        <td className="tabular py-2.5 text-right">
                          {m.diff == null ? "—" : `${m.diff > 0 ? "+" : ""}${m.diff}${u}`}
                          {m.pct != null && (
                            <span className="ml-1 text-xs text-muted">
                              ({m.pct > 0 ? "+" : ""}
                              {m.pct}%)
                            </span>
                          )}
                        </td>
                        <td className={cn("py-2.5 text-right", cls)}>{word}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </section>
          {cmp.data && (
            <section>
              <SectionHead
                n="03"
                title="Coach review"
                hint="Written from the measured changes only"
              />
              <div
                className="max-w-[72ch] whitespace-pre-wrap font-display text-[17px] leading-8"
                data-testid="compare-review"
              >
                {cmp.data.coach_review}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
