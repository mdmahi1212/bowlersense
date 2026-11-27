"use client";

import Link from "next/link";
import { PageHead } from "@/components/ui/PageHead";
import { Empty, ErrorBox, Loading } from "@/components/ui/States";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/useAsync";
import { cleanName, fmtDate } from "@/lib/utils";

/** Every downloadable report: the PDF (with your measurements and progress appended) and
 *  the slow-motion highlight reel, per analysed session. */
export default function ReportsPage() {
  const list = useAsync(() => api.sessions(), []);
  if (list.error) return <ErrorBox error={list.error} />;
  if (!list.data) return <Loading />;
  const done = list.data.filter((s) => s.status === "done");
  return (
    <div className="space-y-10">
      <PageHead
        kicker="Archive"
        title="Reports"
        deck="PDF reports and slow-motion highlight reels for every analysed session. Posters and clips for single deliveries are on each delivery's page."
      />
      {done.length === 0 ? (
        <Empty title="No analysed sessions yet" />
      ) : (
        <ul className="divide-y divide-border border-y border-border" data-testid="reports-list">
          {done.map((s) => (
            <li key={s.id} className="flex flex-wrap items-baseline gap-4 py-3">
              <Link
                href={`/sessions/${s.id}`}
                className="min-w-0 flex-1 truncate hover:text-accent"
              >
                {cleanName(s.original_name)}
                <span className="ml-2 text-xs text-muted">{fmtDate(s.created_at)}</span>
              </Link>
              <a
                href={api.reportUrl(s.id)}
                download
                className="text-sm text-accent hover:underline"
              >
                PDF report
              </a>
              <a href={api.reelUrl(s.id)} download className="text-sm text-accent hover:underline">
                Highlight reel
              </a>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
