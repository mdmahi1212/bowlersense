"use client";

import Link from "next/link";
import { use, useState } from "react";
import { CalibrationPanel } from "@/components/CalibrationPanel";
import { CoachChat } from "@/components/CoachChat";
import { FatigueTrend } from "@/components/FatigueTrend";
import { VerdictWord, sessionVerdict } from "@/components/LegalityVerdict";
import { PersonPicker } from "@/components/PersonPicker";
import { PitchMap } from "@/components/PitchMap";
import { StatusBadge } from "@/components/StatusBadge";
import { Card } from "@/components/ui/Card";
import { Empty, ErrorBox, Loading } from "@/components/ui/States";
import { api, fileUrl, type SessionEvent } from "@/lib/api";
import type { SessionOut, SessionResult } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";
import { useSessionStatus } from "@/lib/useSessionStatus";
import { CountUp } from "@/components/motion/CountUp";
import { PageHead } from "@/components/ui/PageHead";
import { ReadinessSpell } from "@/components/ReadinessSpell";
import { RulesTable } from "@/components/RulesTable";
import { QualityCard, ViewArmCard } from "@/components/SessionCards";
import { ReleaseConsistency } from "@/components/ReleaseConsistency";
import { RiskGauge } from "@/components/RiskGauge";
import type { Arm } from "@/lib/pose";
import { SectionHead } from "@/components/ui/SectionHead";
import { bandOf, bandStyle, cleanName, cn, extensionOf, fmt } from "@/lib/utils";

function eventOf(s: SessionOut): SessionEvent {
  return {
    status: s.session.status,
    progress: s.job?.progress ?? 0,
    stage: s.job?.stage ?? null,
    attempts: s.job?.attempts ?? 0,
    error: s.session.error,
  };
}

export default function SessionPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const session = useAsync(() => api.session(id), [id]);
  if (session.error) {
    return (
      <ErrorBox
        error={session.error}
        action={
          <Link href="/sessions" className="text-accent underline">
            Back to sessions
          </Link>
        }
      />
    );
  }
  if (!session.data) return <Loading label="Loading session…" />;
  return (
    <SessionView key={session.data.session.status} out={session.data} reload={session.reload} />
  );
}

function SessionView({ out, reload }: { out: SessionOut; reload: () => void }) {
  const id = out.session.id;
  const live = useSessionStatus(id, eventOf(out), reload); // fetch the results once finished
  const status = live?.status ?? out.session.status;
  const [picking, setPicking] = useState(status === "failed");
  const r = out.result;

  return (
    <div className="space-y-4">
      <PageHead
        kicker={
          <>
            <Link href="/sessions" className="hover:text-foreground">
              Sessions
            </Link>{" "}
            / Session report
          </>
        }
        title={cleanName(out.session.original_name)}
        deck={
          r
            ? `${r.deliveries.length} deliver${r.deliveries.length === 1 ? "y" : "ies"}, ${r.bowling_arm}-arm bowler, filmed ${r.view}-on.`
            : `Session ${id.slice(0, 8)}`
        }
        aside={
          <>
            {status !== "deleted" && status !== "done" && <StatusBadge status={status} />}
            {(status === "done" || status === "failed") && (
              <button
                type="button"
                onClick={() => setPicking((o) => !o)}
                className="text-muted underline-offset-4 hover:text-foreground hover:underline"
              >
                {picking ? "Close bowler picker" : "Wrong bowler?"}
              </button>
            )}
            {status === "done" && <StandardButton out={out} reload={reload} />}
            {status === "done" && (
              <a
                href={api.reelUrl(id)}
                download
                className="rounded-full border border-border-strong px-4 py-2 hover:bg-surface-2"
                title="Best and worst deliveries in slow motion (takes a few seconds the first time)"
              >
                Highlight reel
              </a>
            )}
            {status === "done" && (
              <a
                href={api.reportUrl(id)}
                download
                className="rounded-full bg-accent px-4 py-2 font-medium text-on-accent hover:bg-accent-strong"
              >
                Download PDF report
              </a>
            )}
          </>
        }
      />

      {picking && (
        <Card>
          <p className="mb-3 text-sm text-muted">
            If the skeleton follows someone other than the bowler, pick the right person and the
            video is analysed again.
          </p>
          <PersonPicker sessionId={id} onChosen={reload} />
        </Card>
      )}
      {(status === "queued" || status === "processing") && <Progress event={live} sessionId={id} />}
      {status === "failed" && (
        <ErrorBox
          error={(live?.error ?? out.session.error ?? "The analysis failed.").split("\n")[0]}
          action={
            <Link href="/" className="text-accent underline">
              Try another video
            </Link>
          }
        />
      )}
      {status === "deleted" && <Empty title="This session was deleted." />}
      {status === "done" && r && <Results out={out} result={r} reload={reload} />}
      {status === "done" && !r && <Loading label="Loading results…" />}
    </div>
  );
}

function Progress({ event, sessionId }: { event: SessionEvent | null; sessionId: string }) {
  const pct = Math.round(event?.progress ?? 0);
  return (
    <Card aria-live="polite">
      <div className="mb-2 flex justify-between text-sm">
        <span>
          {event?.status === "queued"
            ? "Waiting for the worker…"
            : `Analysing: ${event?.stage ?? "starting"}`}
          {event && event.attempts > 1 ? ` (attempt ${event.attempts})` : ""}
        </span>
        <span>{pct}%</span>
      </div>
      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        className="h-1.5 overflow-hidden rounded-full bg-surface-2"
      >
        <div className="h-full bg-accent transition-all" style={{ width: `${pct}%` }} />
      </div>
      <p className="mt-2 text-xs text-muted">
        Pose estimation on a CPU can take a few minutes for a long video. You can leave this page.{" "}
        <button
          type="button"
          onClick={() => api.cancel(sessionId).catch(() => undefined)}
          className="text-bad underline-offset-2 hover:underline"
        >
          Cancel the analysis
        </button>
      </p>
    </Card>
  );
}

function Results({
  out,
  result,
  reload,
}: {
  out: SessionOut;
  result: SessionResult;
  reload: () => void;
}) {
  const [calibrating, setCalibrating] = useState(false);
  const bowlers = useAsync(() => api.bowlers(), []);
  const bowler = bowlers.data?.find((b) => b.id === out.session.bowler_id) ?? null;
  const heightCm = bowler?.height_cm ?? null;
  const ds = result.deliveries;
  const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
  const scored = ds.map((d) => d.technique_score).filter((v): v is number => v != null);
  const technique = scored.length ? avg(scored) : null;
  const risks = ds.map((d) => d.injury.overall).filter((v): v is number => v != null);
  const injury = risks.length ? avg(risks) : null;
  const flagged = ds.filter((d) => d.legality.flagged).length;
  const allVerified = ds.every((d) => d.legality.screened);
  const measuredExt = ds.map((d) => extensionOf(d.legality)).filter((v): v is number => v != null);
  const maxExt = measuredExt.length ? Math.max(...measuredExt) : null;
  const limit = ds[0]?.legality.threshold_deg ?? 15;
  const reason = ds.find((d) => !d.legality.screened)?.legality.not_screened_reason;
  const learned = ds.filter((d) => d.legality.method === "learned").length;
  const angleMeasured = ds.filter(
    (d) => d.legality.method !== "learned" && d.legality.measured,
  ).length;
  const band = injury == null ? null : bandStyle[bandOf(injury)];
  const faultCounts = new Map<string, number>();
  ds.forEach((d) =>
    d.faults.forEach((f) => faultCounts.set(f.name, (faultCounts.get(f.name) ?? 0) + 1)),
  );
  const topFaults = [...faultCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);
  const calibrated = ds.map((d) => d.speed_kmh).filter((v): v is number => v !== null);
  const rough = ds.map((d) => d.speed_estimate_kmh).filter((v): v is number => v != null);
  const speeds = calibrated.length ? calibrated : rough;
  const types = ds.map((d) => d.delivery_type?.delivery_type).filter(Boolean);
  const fast = types.filter((t) => t === "fast").length;

  return (
    <>
      {/* verdict + headline numbers */}
      <section
        data-reveal
        className="panel grid gap-10 p-6 md:p-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]"
      >
        <div>
          <p className="kicker">Legality screening</p>
          <div className="mt-4">
            <VerdictWord
              verdict={sessionVerdict(ds.map((d) => d.legality.verdict))}
              verified={allVerified}
              measured={ds.some((d) => d.legality.measured)}
            />
          </div>
          <p className="mt-5 max-w-xl font-display text-xl leading-snug">
            {angleMeasured === 0 && learned > 0 ? (
              <>
                This footage can&apos;t show the elbow straighten, so a learned check judged the
                arm&apos;s shape before release against the {limit.toFixed(0)}° rule
                {ds.length > 1 && ` (each delivery judged on its own: ${flagged} illegal)`}.
              </>
            ) : measuredExt.length === 0 ? (
              <>
                The elbow couldn&apos;t be measured between arm-horizontal and release, so there is
                no angle to judge against the {limit.toFixed(0)}° limit.
              </>
            ) : (
              <>
                The elbow straightened at most{" "}
                <span className="tabular text-accent">{fmt(maxExt, 1, "°")}</span> between
                arm-horizontal and release, against a {limit.toFixed(0)}° limit
                {ds.length > 1 && ` (each delivery judged on its own: ${flagged} illegal)`}.
                {learned > 0 && ` ${learned} decided by the learned check, not the angle.`}
              </>
            )}
          </p>
          <p className="mt-2 max-w-xl text-sm text-muted">
            The ICC rule measures how much the elbow <i>straightens</i> from arm-horizontal to ball
            release (hyperextension excluded), not how straight it is at release: a near-straight
            arm at release can still be over the limit if it was bent just before. Open a delivery
            to see both angles.
          </p>
          {!allVerified && reason && (
            <p className="mt-4 max-w-xl border-l-2 border-warn pl-4 text-sm leading-relaxed text-muted">
              <span className="font-medium text-warn">Why it isn&apos;t certain. </span>
              {reason.replace(/^Unverified:\s*/, "")}{" "}
              {learned > 0
                ? "The learned check decides from the arm's shape before release, so treat it as a guide and re-film side-on at 120+ fps to measure the angle."
                : "The verdict is read straight from the angle, so treat it as a guide and re-film side-on at 120+ fps to confirm."}
            </p>
          )}
          <p className="mt-4 text-xs text-muted">
            2D video screening, not the official ICC test (which uses 3D motion capture).
          </p>
        </div>
        <dl className="grid grid-cols-2 self-start overflow-hidden rounded-2xl border border-border bg-surface-2/40">
          <Stat
            label="Technique"
            value={technique == null ? "—" : technique.toFixed(0)}
            unit="/100"
            testId="technique-score"
          />
          <Stat
            label="Injury load"
            value={injury == null ? "—" : injury.toFixed(0)}
            unit={injury == null ? "" : "/100"}
            note={band ? band.label : "not measurable in this clip"}
            noteCls={band?.text}
          />
          <Stat
            label="Consistency"
            value={fmt(result.consistency_score)}
            unit={result.consistency_score === null ? "" : "/100"}
            note={result.consistency_score === null ? "needs 2+ deliveries" : undefined}
          />
          <Stat
            label="Fatigue"
            value={result.fatigue.drifts.length ? result.fatigue.fatigue_index.toFixed(0) : "—"}
            unit={result.fatigue.drifts.length ? "/100" : ""}
            note={
              !result.fatigue.drifts.length
                ? `needs more than ${result.fatigue.baseline_deliveries} deliveries`
                : result.fatigue.alert
                  ? "drift alert"
                  : "no drift"
            }
            noteCls={result.fatigue.alert ? "text-warn" : undefined}
          />
        </dl>
      </section>

      {/* load, faults, release */}
      <section className="grid gap-4 lg:grid-cols-[260px_minmax(0,1fr)_minmax(0,1fr)]">
        <div className="panel p-5" data-reveal>
          <p className="kicker mb-3">Injury load</p>
          {injury == null ? (
            <p className="text-sm text-muted">Not measurable in this clip.</p>
          ) : (
            <RiskGauge score={injury} />
          )}
        </div>
        <div className="panel p-5" data-reveal style={{ "--d": "120ms" } as React.CSSProperties}>
          <p className="kicker mb-3">Recurring faults</p>
          {topFaults.length === 0 ? (
            <p className="text-muted">No technique faults found.</p>
          ) : (
            <ul className="space-y-3">
              {topFaults.map(([name, n]) => (
                <li key={name}>
                  <div className="flex justify-between text-sm">
                    <span>{name}</span>
                    <span className="tabular text-muted">
                      {n}/{ds.length}
                    </span>
                  </div>
                  <div className="mt-1.5 h-px bg-border" data-reveal>
                    <div
                      className="grow h-0.5 -translate-y-px bg-accent"
                      style={{ width: `${(100 * n) / ds.length}%` }}
                    />
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
        <dl
          className="grid grid-cols-2 content-start gap-6"
          data-reveal
          style={{ "--d": "240ms" } as React.CSSProperties}
        >
          <div>
            <dt className="kicker">Top speed</dt>
            <dd className="mt-1 font-display text-4xl leading-none">
              {speeds.length ? <CountUp value={Math.max(...speeds)} /> : "—"}
              <span className="ml-1 text-sm text-muted">{speeds.length ? "km/h" : ""}</span>
            </dd>
            <p className="mt-1 text-xs text-muted">
              {calibrated.length
                ? "from the calibrated pitch"
                : rough.length
                  ? "rough estimate (no calibration): calibrate for accuracy"
                  : "calibrate the pitch for speed"}
            </p>
          </div>
          <div>
            <dt className="kicker">Delivery type</dt>
            <dd className="mt-1 font-display text-4xl leading-none">
              {types.length === 0 ? "—" : fast >= types.length - fast ? "Pace" : "Spin"}
            </dd>
            <p className="mt-1 text-xs text-muted">
              {types.length
                ? `${fast} pace · ${types.length - fast} spin (model estimate)`
                : "not classified"}
            </p>
          </div>
        </dl>
      </section>

      <section className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,1.3fr)]">
        <div className="panel p-5">
          <SectionHead title="Recording quality" hint="Measured from the video" />
          <QualityCard result={result} />
        </div>
        <div className="panel p-5">
          <SectionHead title="Camera view & bowling arm" hint="Correct them if they're wrong" />
          <ViewArmCard sessionId={out.session.id} result={result} onQueued={reload} />
        </div>
        <div className="panel p-5">
          <SectionHead title="Bowling rules" hint="Every delivery, every rule we can check" />
          {result.session_rules.length > 0 && <RulesTable rules={result.session_rules} />}
          <ul className="mt-3 space-y-1 text-sm">
            {ds.map((d) => (
              <li key={d.delivery_idx} className="flex flex-wrap gap-x-3 gap-y-1">
                <span className="text-muted">Ball {d.delivery_idx + 1}:</span>
                {d.rules
                  .filter((r) => r.result !== "NOT_DETECTABLE")
                  .map((r) => (
                    <span key={r.rule_id}>
                      {r.name}{" "}
                      <b
                        className={
                          r.result === "LEGAL"
                            ? "text-good"
                            : r.result === "ILLEGAL"
                              ? "text-bad"
                              : "text-warn"
                        }
                      >
                        {r.result.replace("_", " ").toLowerCase()}
                      </b>
                    </span>
                  ))}
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="panel p-5 md:p-6">
        <SectionHead
          title="Readiness and workload"
          hint="How the bowler felt, overs bowled against age limits, and load warnings"
        />
        <ReadinessSpell out={out} balls={ds.length} />
      </section>

      <section className="panel p-5 md:p-6">
        <SectionHead
          title="Release consistency"
          hint="Where the ball left the hand on every delivery, relative to the hips"
        />
        <ReleaseConsistency
          posePath={result.artifacts.pose}
          deliveries={ds}
          arm={result.bowling_arm as Arm}
          heightCm={heightCm}
        />
      </section>

      {/* deliveries */}
      <section className="panel p-5 md:p-6">
        <SectionHead n="01" title="Deliveries" hint="Open one to step through it frame by frame" />
        <ul className="divide-y divide-border border-b border-border">
          {ds.map((d, i) => {
            const b = d.injury.overall == null ? null : bandStyle[bandOf(d.injury.overall)];
            const href = out.delivery_ids[i] ? `/deliveries/${out.delivery_ids[i]}` : null;
            return (
              <li
                key={d.delivery_idx}
                data-reveal
                style={{ "--d": `${Math.min(i, 8) * 70}ms` } as React.CSSProperties}
                className="grid grid-cols-[2.5rem_minmax(0,1fr)_auto] items-center gap-4 py-4 sm:grid-cols-[2.5rem_9rem_7rem_minmax(0,1fr)_auto]"
              >
                <span className="font-display text-3xl leading-none">{d.delivery_idx + 1}</span>
                <span>
                  <VerdictWord
                    verdict={d.legality.verdict}
                    size="sm"
                    verified={d.legality.screened}
                    measured={d.legality.measured}
                  />
                  {d.legality.method === "learned" ? (
                    <span className="ml-2 text-xs text-muted">learned check</span>
                  ) : (
                    <span className="tabular ml-2 text-sm">
                      {fmt(extensionOf(d.legality), 1, "°")}
                    </span>
                  )}
                </span>
                <span className="hidden text-sm sm:block">
                  Technique{" "}
                  <b className="tabular">
                    {d.technique_score == null ? "—" : d.technique_score.toFixed(0)}
                  </b>
                </span>
                <span className="hidden min-w-0 truncate text-sm text-muted sm:block">
                  <span className={b ? b.text : "text-muted"}>
                    {b ? `${b.label} load` : "Load not measured"}
                  </span>
                  {d.faults.length > 0 && ` · ${d.faults.map((f) => f.name).join(", ")}`}
                  {d.speed_kmh !== null && ` · ${fmt(d.speed_kmh, 0, " km/h")}`}
                </span>
                {href && (
                  <Link
                    href={href}
                    className="justify-self-end rounded-full border border-border-strong px-3 py-1 text-sm hover:bg-surface-2"
                  >
                    Details
                  </Link>
                )}
              </li>
            );
          })}
        </ul>
      </section>

      {/* contact sheet */}
      {ds.some((d) => d.keyframes.release) && (
        <section className="panel p-5 md:p-6">
          <SectionHead
            title="Contact sheet"
            hint={`Every delivery found in the video, at its release frame${ds.length > 1 ? " (cut automatically)" : ""}`}
          />
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
            {ds.map((d, i) => {
              const src = d.keyframes.release;
              const href = out.delivery_ids[i] ? `/deliveries/${out.delivery_ids[i]}` : null;
              const body = (
                <>
                  <div className="aspect-[3/4] overflow-hidden bg-plate">
                    {src && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={fileUrl(src)}
                        alt={`Delivery ${d.delivery_idx + 1} at release`}
                        className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-105"
                        loading="lazy"
                      />
                    )}
                  </div>
                  <div className="mt-2 flex items-baseline justify-between">
                    <span className="font-display text-xl">{d.delivery_idx + 1}</span>
                    <VerdictWord
                      verdict={d.legality.verdict}
                      size="sm"
                      verified={d.legality.screened}
                      measured={d.legality.measured}
                    />
                  </div>
                  <p className="tabular text-xs text-muted">
                    Technique {d.technique_score == null ? "—" : d.technique_score.toFixed(0)} ·{" "}
                    {d.legality.method === "learned"
                      ? "learned check"
                      : `elbow ${fmt(extensionOf(d.legality), 1, "°")}`}
                  </p>
                </>
              );
              return (
                <div
                  key={d.delivery_idx}
                  data-reveal
                  style={{ "--d": `${i * 60}ms` } as React.CSSProperties}
                >
                  {href ? (
                    <Link href={href} className="group block">
                      {body}
                    </Link>
                  ) : (
                    body
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* coach */}
      <section className="grid gap-4 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <div className="panel p-5">
          <SectionHead
            n="02"
            title="Coach report"
            hint={
              result.coach_source === "ollama"
                ? "Written by your local LLM coach"
                : "Rule-based report (local LLM not used)"
            }
          />
          <div
            className="max-w-[68ch] whitespace-pre-wrap text-[15.5px] leading-7"
            data-testid="coach-report"
          >
            {result.coach_report.replace(/\*\*/g, "")}
          </div>
        </div>
        <div className="panel p-5">
          <SectionHead title="Ask the coach" hint="Answers use this session's numbers" />
          <CoachChat sessionId={out.session.id} />
        </div>
      </section>

      {/* trends */}
      <section className="grid gap-4 lg:grid-cols-2">
        <div className="panel p-5">
          <SectionHead
            n="03"
            title="Fatigue drift"
            hint={
              result.workload.acwr !== null
                ? `Workload ACWR ${result.workload.acwr.toFixed(2)}${result.workload.flagged ? " (high)" : ""}`
                : result.workload.note
            }
          />
          <FatigueTrend fatigue={result.fatigue} />
          {result.fatigue.alert_reasons.length > 0 && (
            <p className="mt-2 text-sm text-warn">{result.fatigue.alert_reasons.join(" ")}</p>
          )}
        </div>
        <div className="panel p-5">
          <SectionHead
            title="Pitch map"
            hint="Ball speed, line and length need a calibrated pitch"
            aside={
              <button
                type="button"
                onClick={() => setCalibrating((c) => !c)}
                className="text-sm text-accent hover:underline"
              >
                {calibrating ? "Close" : "Calibrate pitch"}
              </button>
            }
          />
          {calibrating ? (
            <CalibrationPanel
              sessionId={out.session.id}
              initial={out.session.calibration}
              onSaved={() => {
                setCalibrating(false);
                reload();
              }}
            />
          ) : (
            <PitchMap deliveries={ds} />
          )}
        </div>
      </section>

      {result.similar_pros.length > 0 && (
        <section className="panel p-5 md:p-6">
          <SectionHead
            n="04"
            title="Closest reference actions"
            aside={
              <Link href="/compare" className="text-sm text-accent hover:underline">
                Compare side by side
              </Link>
            }
          />
          <ul className="grid gap-x-10 gap-y-4 sm:grid-cols-3">
            {result.similar_pros.map(([name, sim]) => (
              <li key={name} className="text-sm">
                <div className="flex justify-between">
                  <span>{name}</span>
                  <span className="tabular text-muted">{sim.toFixed(0)}%</span>
                </div>
                <div className="mt-2 h-px bg-border" data-reveal>
                  <div
                    className="grow h-0.5 -translate-y-px bg-accent"
                    style={{ width: `${sim}%` }}
                  />
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      {result.quality_warnings.length > 0 && (
        <p className="text-sm text-muted">
          <span className="text-warn">Recording: </span>
          {result.quality_warnings.join(" ")}
        </p>
      )}
      <p className="text-xs text-muted">
        Injury load is a rule-based estimate, not medical advice.
      </p>
    </>
  );
}

function Stat({
  label,
  value,
  unit,
  note,
  noteCls,
  testId,
}: {
  label: string;
  value: string;
  unit: string;
  note?: string;
  noteCls?: string;
  testId?: string;
}) {
  return (
    <div className="border-b border-border px-6 py-5 [&:nth-last-child(-n+2)]:border-b-0">
      <dt className="kicker">{label}</dt>
      <dd className="mt-2 flex items-baseline gap-1">
        <span className="font-display text-6xl leading-none" data-testid={testId}>
          <CountUp value={value} />
        </span>
        <span className="text-sm text-muted">{unit}</span>
      </dd>
      {note && <p className={cn("mt-2 text-sm", noteCls ?? "text-muted")}>{note}</p>}
    </div>
  );
}

/** Mark this session as a standard (coach reference / best session) for comparisons. */
function StandardButton({ out, reload }: { out: SessionOut; reload: () => void }) {
  const on = Boolean((out.session.options as { standard?: boolean } | null)?.standard);
  return (
    <button
      type="button"
      onClick={() =>
        api
          .setStandard(out.session.id, !on, on ? "" : "Standard")
          .then(reload)
          .catch(() => undefined)
      }
      className="rounded-full border border-border-strong px-4 py-2 hover:bg-surface-2"
    >
      {on ? "Standard ✓" : "Mark as standard"}
    </button>
  );
}
