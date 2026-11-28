"use client";

import Link from "next/link";
import { PageHead } from "@/components/ui/PageHead";
import { SectionHead } from "@/components/ui/SectionHead";
import { ErrorBox, Loading } from "@/components/ui/States";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/useAsync";
import { cleanName, cn } from "@/lib/utils";

type Bench = Record<
  string,
  {
    deliveries: number;
    bowling_arm_accuracy: number;
    wrist_dropout_near_release: number;
    wrist_conf_near_release: number;
    release_learned?: { within_1: number; mae_ms: number };
    release_rules: { within_1: number; mae_ms: number };
  }
>;

/** What is installed, what actually runs, how fast it ran, and only measured accuracy. */
export default function ModelsPage() {
  const m = useAsync(() => api.models(), []);
  if (m.error) return <ErrorBox error={m.error} />;
  if (!m.data) return <Loading label="Reading the models…" />;
  const d = m.data;
  const bench = d.pose_benchmark as Bench | null;
  return (
    <div className="space-y-4">
      <PageHead
        kicker="System"
        title="Models"
        deck="The models on this computer, the ones in use, measured run times, and accuracy only where it was measured against labels."
        aside={
          <Link
            href="/evaluation"
            className="rounded-full border border-border-strong px-4 py-2 text-sm hover:bg-surface-2"
          >
            Full evaluation report
          </Link>
        }
      />
      <section className="panel p-5 md:p-6">
        <SectionHead
          n="01"
          title="Device and profile"
          hint={`Accuracy profile: ${d.accuracy_profile}`}
        />
        <div className="flex flex-wrap gap-6 text-sm">
          {Object.entries(d.device).map(([k, v]) => (
            <span key={k}>
              <span className="text-muted">{k.replace(/_/g, " ")}: </span>
              <b className={v ? "text-good" : "text-muted"}>{v ? "yes" : "no"}</b>
            </span>
          ))}
        </div>
      </section>
      <section className="panel p-5 md:p-6">
        <SectionHead n="02" title="Installed models" />
        <table className="w-full text-sm" data-testid="models-table">
          <thead>
            <tr className="kicker border-b border-border-strong text-left">
              <th className="py-2">Role</th>
              <th className="py-2">File</th>
              <th className="py-2">Input</th>
              <th className="py-2 text-right">Size</th>
              <th className="py-2 text-right">Status</th>
            </tr>
          </thead>
          <tbody>
            {d.models.map((x) => (
              <tr key={x.role} className="border-b border-border">
                <td className="py-2.5">{x.role}</td>
                <td className="tabular py-2.5 text-xs" title={x.sha256 ?? undefined}>
                  {x.file}
                </td>
                <td className="py-2.5 text-muted">{x.input_size}</td>
                <td className="tabular py-2.5 text-right">
                  {x.size_mb == null ? "—" : `${x.size_mb} MB`}
                </td>
                <td
                  className={cn(
                    "py-2.5 text-right",
                    x.in_use ? "text-good" : x.present ? "text-muted" : "text-bad",
                  )}
                >
                  {x.in_use ? "in use" : x.present ? "installed" : "missing"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section className="panel p-5 md:p-6">
        <SectionHead n="03" title="Measured run times" hint="Recent analyses on this computer" />
        {d.recent_runs.length === 0 ? (
          <p className="text-muted">No timed analyses yet: analyse a video to measure.</p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="kicker border-b border-border-strong text-left">
                <th className="py-2">Session</th>
                <th className="py-2 text-right">Frames</th>
                <th className="py-2 text-right">Total</th>
                <th className="py-2 text-right">Frames / s</th>
                <th className="py-2">Slowest stage</th>
              </tr>
            </thead>
            <tbody>
              {d.recent_runs.map((r) => {
                const slow = Object.entries(r.stages_s).sort((a, b) => b[1] - a[1])[0];
                return (
                  <tr key={r.session_id} className="border-b border-border">
                    <td className="py-2.5">{cleanName(r.name)}</td>
                    <td className="tabular py-2.5 text-right">{r.frames}</td>
                    <td className="tabular py-2.5 text-right">{r.total_s.toFixed(1)} s</td>
                    <td className="tabular py-2.5 text-right">
                      {r.total_s > 0 ? (r.frames / r.total_s).toFixed(1) : "—"}
                    </td>
                    <td className="py-2.5 text-muted">
                      {slow ? `${slow[0]} (${slow[1].toFixed(1)} s)` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>
      <section className="panel p-5 md:p-6">
        <SectionHead n="04" title="Measured accuracy" hint={d.evaluation_note} />
        {bench ? (
          <table className="w-full text-sm">
            <thead>
              <tr className="kicker border-b border-border-strong text-left">
                <th className="py-2">Pose set-up (85 held-out real clips)</th>
                <th className="py-2 text-right">Release ±1 frame</th>
                <th className="py-2 text-right">Arm correct</th>
                <th className="py-2 text-right">Wrist lost near release</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(bench).map(([name, b]) => (
                <tr key={name} className="border-b border-border">
                  <td className="py-2.5">{name}</td>
                  <td className="tabular py-2.5 text-right">
                    {((b.release_learned ?? b.release_rules).within_1 * 100).toFixed(1)}%
                  </td>
                  <td className="tabular py-2.5 text-right">
                    {(b.bowling_arm_accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="tabular py-2.5 text-right">
                    {(b.wrist_dropout_near_release * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="text-muted">Not evaluated: validation dataset required.</p>
        )}
        <p className="mt-3 text-xs text-muted">
          Run-time confidence (how sure a model is on a frame) is not accuracy; accuracy here is
          measured against labelled clips only.
        </p>
      </section>
    </div>
  );
}
