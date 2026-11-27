"use client";

import Link from "next/link";
import { CountUp } from "@/components/motion/CountUp";
import { StatusBadge } from "@/components/StatusBadge";
import { PageHead } from "@/components/ui/PageHead";
import { SectionHead } from "@/components/ui/SectionHead";
import { Empty, ErrorBox, Loading } from "@/components/ui/States";
import { api } from "@/lib/api";
import type { RuleResult, SessionOut } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";
import { cleanName, cn, fmtDate } from "@/lib/utils";

const RECENT = 8;

/** The overview: recent sessions and what the analyses actually found (all measured). */
export default function DashboardPage() {
  const data = useAsync(async () => {
    const list = await api.sessions();
    const done = list.filter((s) => s.status === "done").slice(0, RECENT);
    const outs = await Promise.all(done.map((s) => api.session(s.id).catch(() => null)));
    return { list, outs: outs.filter((o): o is SessionOut => o?.result != null) };
  }, []);
  if (data.error) return <ErrorBox error={data.error} />;
  if (!data.data) return <Loading label="Loading the overview…" />;
  const { list, outs } = data.data;
  const deliveries = outs.flatMap((o) => o.result!.deliveries);
  const rules = deliveries.flatMap((d) => d.rules);
  const count = (r: RuleResult["result"]) => rules.filter((x) => x.result === r).length;
  const qual = outs.map((o) => o.result!.quality?.score).filter((v): v is number => v != null);
  const running = list.filter((s) => s.status === "queued" || s.status === "processing");

  return (
    <div className="space-y-12">
      <PageHead
        kicker="Overview"
        title="Dashboard"
        deck={`The last ${outs.length} analysed sessions. Every figure comes from those analyses.`}
        aside={
          <Link href="/" className="bg-foreground px-4 py-2 text-background hover:bg-accent">
            Analyse a video
          </Link>
        }
      />
      {list.length === 0 ? (
        <Empty title="No sessions yet">
          <Link href="/" className="text-accent underline">
            Upload a video
          </Link>{" "}
          to get started.
        </Empty>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-8 border-t border-foreground pt-6 md:grid-cols-4">
            {(
              [
                ["Sessions", list.length, ""],
                ["Deliveries analysed", deliveries.length, `in the last ${outs.length} sessions`],
                [
                  "Average recording quality",
                  qual.length ? Math.round(qual.reduce((a, b) => a + b, 0) / qual.length) : null,
                  "/100",
                ],
                ["Running now", running.length, running.length ? "analysing" : "idle"],
              ] as const
            ).map(([k, v, sub]) => (
              <div key={k}>
                <dt className="kicker">{k}</dt>
                <dd className="mt-2 font-display text-5xl leading-none">
                  {v == null ? "—" : <CountUp value={v} />}
                </dd>
                <p className="mt-1 text-xs text-muted">{sub}</p>
              </div>
            ))}
          </dl>
          <section>
            <SectionHead
              n="01"
              title="Rule outcomes"
              hint="Every rule on every delivery of these sessions"
            />
            <div className="flex flex-wrap gap-8 text-sm">
              {(
                [
                  ["LEGAL", "Legal", "text-good"],
                  ["ILLEGAL", "Illegal", "text-bad"],
                  ["POSSIBLE_VIOLATION", "Possible violation", "text-warn"],
                  ["INCONCLUSIVE", "Inconclusive", "text-muted"],
                  ["NOT_DETECTABLE", "Not detectable", "text-muted"],
                ] as const
              ).map(([k, l, cls]) => (
                <span key={k}>
                  <b className={cn("font-display text-3xl", cls)}>{count(k)}</b>{" "}
                  <span className="text-muted">{l}</span>
                </span>
              ))}
            </div>
          </section>
          <section>
            <SectionHead n="02" title="Recent sessions" />
            <ul className="divide-y divide-border border-y border-border">
              {list.slice(0, 10).map((s) => {
                const o = outs.find((x) => x.session.id === s.id);
                const r = o?.result;
                return (
                  <li
                    key={s.id}
                    className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-4 py-3 md:grid-cols-[minmax(0,1fr)_8rem_8rem_8rem]"
                  >
                    <Link href={`/sessions/${s.id}`} className="truncate hover:text-accent">
                      {cleanName(s.original_name)}
                      <span className="ml-2 text-xs text-muted">{fmtDate(s.created_at)}</span>
                    </Link>
                    <StatusBadge status={s.status} />
                    <span className="hidden text-sm text-muted md:block">
                      {r
                        ? `${r.deliveries.length} ball${r.deliveries.length === 1 ? "" : "s"}`
                        : ""}
                    </span>
                    <span className="hidden text-sm text-muted md:block">
                      {r?.quality ? `quality ${r.quality.score.toFixed(0)}` : ""}
                    </span>
                  </li>
                );
              })}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
