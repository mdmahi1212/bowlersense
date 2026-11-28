"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { StatusBadge } from "@/components/StatusBadge";
import { Button } from "@/components/ui/Button";
import { Icon } from "@/components/ui/Icon";
import { PageHead } from "@/components/ui/PageHead";
import { Empty, ErrorBox, Loading } from "@/components/ui/States";
import { api, errorText } from "@/lib/api";
import type { SessionRecord } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";
import { cleanName, cn, fmtDate } from "@/lib/utils";

const FILTERS: [SessionRecord["status"] | "all", string][] = [
  ["all", "All"],
  ["done", "Analysed"],
  ["processing", "Analysing"],
  ["queued", "Queued"],
  ["failed", "Failed"],
];

export default function SessionsPage() {
  return (
    <Suspense fallback={<Loading />}>
      <Sessions />
    </Suspense>
  );
}

function Sessions() {
  const q = useSearchParams();
  const router = useRouter();
  const text = q.get("q") ?? "";
  const [bowlerId, setBowlerId] = useState("");
  const [status, setStatus] = useState<(typeof FILTERS)[number][0]>("all");
  const bowlers = useAsync(() => api.bowlers(), []);
  const sessions = useAsync(() => api.sessions(bowlerId || undefined), [bowlerId]);
  const [error, setError] = useState<string | null>(null);
  const names = new Map((bowlers.data ?? []).map((b) => [b.id, b.name]));
  const all = sessions.data ?? [];
  const matches = all.filter((s) =>
    text ? cleanName(s.original_name).toLowerCase().includes(text.toLowerCase()) : true,
  );
  const shown = matches.filter((s) => status === "all" || s.status === status);

  async function remove(id: string) {
    if (!window.confirm("Delete this session and its files? This can't be undone.")) return;
    try {
      await api.deleteSession(id);
      sessions.reload();
    } catch (err) {
      setError(errorText(err));
    }
  }

  return (
    <div>
      <PageHead
        kicker="02 · Archive"
        title="Sessions"
        deck={`${all.length} clip${all.length === 1 ? "" : "s"} analysed on this computer, newest first.`}
        aside={
          <Link
            href="/sessions/compare"
            className="inline-flex items-center gap-2 rounded-full border border-border-strong px-4 py-2 text-sm transition-colors hover:bg-surface-2"
          >
            <Icon name="compare" size={16} />
            Compare two sessions
          </Link>
        }
      />
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <label className="flex w-full items-center gap-2 rounded-full border border-border bg-surface/70 px-3.5 py-2 text-sm focus-within:border-accent/60 sm:w-72">
          <Icon name="search" size={16} className="text-muted" />
          <input
            value={text}
            onChange={(e) => {
              const v = e.target.value;
              router.replace(v ? `/sessions?q=${encodeURIComponent(v)}` : "/sessions");
            }}
            placeholder="Search by file name"
            aria-label="Search sessions by file name"
            className="min-w-0 flex-1 bg-transparent outline-none placeholder:text-muted"
          />
        </label>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Filter by status">
          {FILTERS.map(([k, l]) => {
            const n = k === "all" ? matches.length : matches.filter((s) => s.status === k).length;
            return (
              <button
                key={k}
                type="button"
                aria-pressed={status === k}
                onClick={() => setStatus(k)}
                className={cn(
                  "inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm transition-colors",
                  status === k
                    ? "border-accent/50 bg-accent/10 text-foreground"
                    : "border-border text-muted hover:text-foreground",
                )}
              >
                {l}
                <span className="tabular rounded-full bg-surface-2 px-1.5 text-[11px]">{n}</span>
              </button>
            );
          })}
        </div>
        <select
          value={bowlerId}
          onChange={(e) => setBowlerId(e.target.value)}
          aria-label="Bowler"
          className="ml-auto rounded-full border border-border bg-surface/70 px-3.5 py-2 text-sm outline-none"
        >
          <option value="">All bowlers</option>
          {(bowlers.data ?? []).map((b) => (
            <option key={b.id} value={b.id}>
              {b.name}
            </option>
          ))}
        </select>
      </div>
      {error && <ErrorBox error={error} />}
      {sessions.loading && !sessions.data && <Loading />}
      {sessions.error && (
        <ErrorBox
          error={sessions.error}
          action={<Button onClick={sessions.reload}>Retry</Button>}
        />
      )}
      {sessions.data && all.length === 0 && (
        <Empty title="No sessions yet">
          <Link href="/" className="text-accent underline">
            Upload a video
          </Link>{" "}
          to get started.
        </Empty>
      )}
      {sessions.data && all.length > 0 && shown.length === 0 && (
        <Empty title="Nothing matches">Try another search or filter.</Empty>
      )}
      {shown.length > 0 && (
        <div className="panel overflow-hidden">
          <div className="kicker hidden grid-cols-[3rem_minmax(0,1fr)_14rem_9rem_4rem] gap-x-6 border-b border-border px-5 py-3 md:grid">
            <span>#</span>
            <span>Clip</span>
            <span>Bowler · date</span>
            <span>Status</span>
            <span />
          </div>
          <ol>
            {shown.map((s, i) => (
              <li
                key={s.id}
                className="rise group grid grid-cols-[3rem_minmax(0,1fr)_auto] items-center gap-x-6 border-b border-border px-5 py-3.5 transition-colors last:border-0 hover:bg-surface-2/50 md:grid-cols-[3rem_minmax(0,1fr)_14rem_9rem_4rem]"
                style={{ "--i": Math.min(i, 12) } as React.CSSProperties}
              >
                <span className="tabular text-xs text-muted">
                  {String(all.length - all.indexOf(s)).padStart(3, "0")}
                </span>
                <Link
                  href={`/sessions/${s.id}`}
                  className="truncate font-medium transition-colors group-hover:text-accent"
                  title={s.original_name ?? undefined}
                >
                  {cleanName(s.original_name)}
                </Link>
                <span className="hidden text-sm text-muted md:block">
                  {s.bowler_id ? (names.get(s.bowler_id) ?? "Unknown bowler") : "No bowler set"}
                  <span className="block text-xs">{fmtDate(s.created_at)}</span>
                </span>
                <span className="hidden md:block">
                  <StatusBadge status={s.status} />
                </span>
                <button
                  type="button"
                  onClick={() => remove(s.id)}
                  aria-label="Delete session"
                  className="justify-self-end text-sm text-muted opacity-0 transition-opacity hover:text-bad focus:opacity-100 group-hover:opacity-100"
                >
                  Delete
                </button>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}
