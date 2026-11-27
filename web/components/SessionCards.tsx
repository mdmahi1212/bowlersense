"use client";

import { useState } from "react";
import { api, errorText } from "@/lib/api";
import type { SessionResult } from "@/lib/types";
import { cn } from "@/lib/utils";

const VIEWS = [
  ["side", "Side-on"],
  ["front", "Front-on"],
  ["behind", "From behind"],
] as const;

/** Recording quality, measured: score and what it is made of. */
export function QualityCard({ result }: { result: SessionResult }) {
  const q = result.quality;
  if (!q) return <p className="text-sm text-muted">Not measured for this session.</p>;
  const parts: [string, string][] = [
    ["resolution", `${q.width}×${q.height}`],
    ["frame_rate", `${q.real_fps.toFixed(0)} fps (real time)`],
    ["sharpness", q.blur_variance == null ? "—" : `Laplacian ${q.blur_variance.toFixed(0)}`],
    [
      "tracking",
      `bowler ${(q.bowler_tracked_frac * 100).toFixed(0)}% · joints ${q.joint_visibility.toFixed(2)}`,
    ],
  ];
  return (
    <div className="space-y-3" data-testid="quality-card">
      <p className="font-display text-4xl leading-none">
        {q.score.toFixed(0)}
        <span className="ml-1 text-sm text-muted">/100</span>
      </p>
      {parts.map(([k, v]) => (
        <div key={k}>
          <div className="flex justify-between text-xs">
            <span className="capitalize text-muted">{k.replace("_", " ")}</span>
            <span className="tabular">{v}</span>
          </div>
          <div className="mt-1 h-1 bg-surface-2">
            <div
              className="h-full bg-foreground/70"
              style={{ width: `${q.components[k] ?? 0}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

/** Camera view and bowling arm: what was detected, how sure, and a one-click correction that
 *  re-analyses from the saved skeleton. */
export function ViewArmCard({
  sessionId,
  result,
  onQueued,
}: {
  sessionId: string;
  result: SessionResult;
  onQueued: () => void;
}) {
  const [view, setView] = useState<string>(result.view);
  const [arm, setArm] = useState<string>(result.bowling_arm);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const changed = view !== result.view || arm !== result.bowling_arm;
  async function apply() {
    setBusy(true);
    setError(null);
    try {
      await api.sessionSettings(sessionId, {
        camera_view: view as "side" | "front" | "behind",
        bowling_arm: arm as "right" | "left",
      });
      onQueued();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }
  const select = "border-b border-foreground/60 bg-transparent py-1.5 outline-none";
  return (
    <div className="space-y-3 text-sm" data-testid="view-arm-card">
      {!result.bowling_arm_confident && (
        <p className="border-l-2 border-warn pl-3 text-warn">
          The bowling arm is a best guess ({result.bowling_arm_method.replace(/_/g, " ")}). Check it
          below.
        </p>
      )}
      <div className="grid grid-cols-2 gap-4">
        <label className="flex flex-col">
          <span className="kicker">
            Camera view · {result.view_source === "user" ? "set by you" : "estimated"}
          </span>
          <select value={view} onChange={(e) => setView(e.target.value)} className={select}>
            {VIEWS.map(([k, l]) => (
              <option key={k} value={k}>
                {l}
                {k === result.view && result.view_source !== "user" ? " (detected)" : ""}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col">
          <span className="kicker">
            Bowling arm ·{" "}
            {result.bowling_arm_method === "profile"
              ? "set by you"
              : result.bowling_arm_confident
                ? "detected"
                : "uncertain"}
          </span>
          <select value={arm} onChange={(e) => setArm(e.target.value)} className={select}>
            <option value="right">Right-arm</option>
            <option value="left">Left-arm</option>
          </select>
        </label>
      </div>
      <button
        type="button"
        disabled={!changed || busy}
        onClick={apply}
        className={cn(
          "px-4 py-2 transition-colors",
          changed
            ? "bg-foreground text-background hover:bg-accent"
            : "border border-border text-muted",
        )}
      >
        {busy ? "Re-analysing…" : "Apply and re-analyse"}
      </button>
      {error && <p className="text-bad">{error}</p>}
      <p className="text-xs text-muted">
        Re-analysis reuses the saved skeleton, so it takes seconds, not minutes.
      </p>
    </div>
  );
}
