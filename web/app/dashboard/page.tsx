"use client";

import Link from "next/link";
import { StatusBadge } from "@/components/StatusBadge";
import { Icon } from "@/components/ui/Icon";
import { PageHead } from "@/components/ui/PageHead";
import { SectionHead } from "@/components/ui/SectionHead";
import { StatTile } from "@/components/ui/Stat";
import { Empty, ErrorBox, Loading } from "@/components/ui/States";
import { api, fileUrl } from "@/lib/api";
import type { RuleResult, SessionOut } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";
import { cleanName, fmtDate } from "@/lib/utils";

const RECENT = 8;

const OUTCOMES = [
  ["LEGAL", "Legal", "var(--good)"],
  ["ILLEGAL", "Illegal", "var(--bad)"],
  ["POSSIBLE_VIOLATION", "Possible violation", "var(--warn)"],
  ["INCONCLUSIVE", "Inconclusive", "var(--data)"],
  ["NOT_DETECTABLE", "Not detectable", "var(--border-strong)"],
] as const;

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
  const thrown = deliveries.filter((d) => d.legality.measured);

  return (
    <div className="space-y-10">
      <PageHead
        kicker="01 · Overview"
        title="Dashboard"
        deck={`The last ${outs.length} analysed sessions. Every figure comes from those analyses.`}
        aside={
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-full bg-accent px-4 py-2 font-medium text-on-accent transition-transform hover:-translate-y-px hover:bg-accent-strong"
          >
            <Icon name="upload" size={16} />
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
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <StatTile
              label="Sessions"
              value={list.length}
              sub="on this computer"
              tint="lime"
              icon="sessions"
            />
            <StatTile
              label="Deliveries analysed"
              value={deliveries.length}
              sub={`${thrown.length} with an elbow measurement`}
              tint="red"
              icon="ball"
              i={1}
            />
            <StatTile
              label="Average recording quality"
              value={qual.length ? Math.round(qual.reduce((a, b) => a + b, 0) / qual.length) : null}
              unit="/100"
              sub="resolution, frame rate, sharpness, tracking"
              tint="amber"
              icon="target"
              i={2}
            />
            <StatTile
              label="Running now"
              value={running.length}
              sub={running.length ? "analysing in the background" : "engine idle"}
              tint="blue"
              icon="pulse"
              i={3}
            />
          </div>

          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)]">
            <section className="panel p-5">
              <SectionHead
                n="02"
                title="Rule outcomes"
                hint={`${rules.length} rule checks across ${deliveries.length} deliveries`}
              />
              {rules.length === 0 ? (
                <p className="text-sm text-muted">No rule checks yet.</p>
              ) : (
                <>
                  <div className="flex h-3 overflow-hidden rounded-full bg-surface-2">
                    {OUTCOMES.map(([k, l, c], i) =>
                      count(k) ? (
                        <div
                          key={k}
                          data-reveal
                          title={`${l}: ${count(k)}`}
                          className="grow h-full"
                          style={
                            {
                              width: `${(count(k) / rules.length) * 100}%`,
                              background: c,
                              "--d": `${150 + i * 90}ms`,
                            } as React.CSSProperties
                          }
                        />
                      ) : null,
                    )}
                  </div>
                  <ul className="mt-5 space-y-2.5 text-sm">
                    {OUTCOMES.map(([k, l, c]) => (
                      <li key={k} className="flex items-center gap-3">
                        <span className="h-2.5 w-2.5 rounded-sm" style={{ background: c }} />
                        <span className="flex-1 text-muted">{l}</span>
                        <span className="tabular">{count(k)}</span>
                        <span className="tabular w-12 text-right text-xs text-muted">
                          {((count(k) / rules.length) * 100).toFixed(0)}%
                        </span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </section>

            <section className="panel p-5">
              <SectionHead
                n="03"
                title="Recent sessions"
                aside={
                  <Link
                    href="/sessions"
                    className="text-sm text-muted transition-colors hover:text-foreground"
                  >
                    View all →
                  </Link>
                }
              />
              <ul className="-mx-2">
                {list.slice(0, 8).map((s, i) => {
                  const o = outs.find((x) => x.session.id === s.id);
                  const r = o?.result;
                  const still = r?.deliveries[0]?.keyframes.release;
                  return (
                    <li key={s.id} className="rise" style={{ "--i": i } as React.CSSProperties}>
                      <Link
                        href={`/sessions/${s.id}`}
                        className="grid grid-cols-[56px_minmax(0,1fr)_auto] items-center gap-4 rounded-xl px-2 py-2 transition-colors hover:bg-surface-2/70 md:grid-cols-[56px_minmax(0,1fr)_6rem_6rem_auto]"
                      >
                        <span className="h-10 w-14 overflow-hidden rounded-lg bg-plate">
                          {still && (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img
                              src={fileUrl(still)}
                              alt=""
                              className="h-full w-full object-cover"
                            />
                          )}
                        </span>
                        <span className="min-w-0">
                          <span className="block truncate">{cleanName(s.original_name)}</span>
                          <span className="block text-xs text-muted">{fmtDate(s.created_at)}</span>
                        </span>
                        <span className="hidden text-sm text-muted md:block">
                          {r
                            ? `${r.deliveries.length} ball${r.deliveries.length === 1 ? "" : "s"}`
                            : ""}
                        </span>
                        <span className="tabular hidden text-sm text-muted md:block">
                          {r?.quality ? `Q ${r.quality.score.toFixed(0)}` : ""}
                        </span>
                        <StatusBadge status={s.status} />
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
