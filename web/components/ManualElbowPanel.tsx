"use client";

import { useState } from "react";
import { api, errorText } from "@/lib/api";
import type { Annotation, DeliveryMetrics } from "@/lib/types";

/** Verify the elbow by hand: measure the shoulder-elbow-wrist angle with the Angle tool on
 *  the frame where the arm is most bent and at release; those measurements then decide the
 *  illegal-action rule ("manually verified"). */
export function ManualElbowPanel({
  deliveryId,
  delivery,
  marks,
  onSaved,
}: {
  deliveryId: string;
  delivery: DeliveryMetrics;
  marks: Annotation[];
  onSaved: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const angles = marks
    .filter((m) => m.kind === "angle" && m.points.length === 3)
    .sort((a, b) => a.frame - b.frame);
  const man = delivery.manual_elbow;

  async function run(fn: () => Promise<unknown>) {
    setBusy(true);
    setError(null);
    try {
      await fn();
      onSaved();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-3 border-t border-border pt-4 text-sm" data-testid="manual-elbow">
      <p className="kicker">Verify by hand</p>
      {man ? (
        <>
          <p>
            Measured by hand on {man.frames.length} frames: most bent{" "}
            <b className="tabular">{Math.min(...man.angles_deg).toFixed(1)}°</b> (frame{" "}
            {man.most_bent_frame}), at release{" "}
            <b className="tabular">{man.angles_deg[man.angles_deg.length - 1].toFixed(1)}°</b>{" "}
            (frame {man.release_frame}): straightened{" "}
            <b className="tabular">{man.extension_deg.toFixed(1)}°</b>. This now decides the
            illegal-action rule.
          </p>
          <button
            type="button"
            disabled={busy}
            onClick={() => run(() => api.clearManualElbow(deliveryId))}
            className="text-muted hover:text-bad"
          >
            Remove the hand measurement
          </button>
        </>
      ) : (
        <>
          <p className="text-muted">
            Use <b>Measure → Angle</b> above the video: click shoulder, elbow, wrist (elbow second)
            on the frame where the arm is most bent after it passes horizontal, and on the release
            frame. Your angle measurements on this delivery: <b>{angles.length}</b>.
          </p>
          <button
            type="button"
            disabled={busy || angles.length < 2}
            onClick={() =>
              run(() =>
                api.setManualElbow(
                  deliveryId,
                  angles.map((a) => ({
                    frame: a.frame,
                    shoulder: a.points[0] as [number, number],
                    elbow: a.points[1] as [number, number],
                    wrist: a.points[2] as [number, number],
                  })),
                ),
              )
            }
            className="rounded-full bg-accent px-4 py-2 font-medium text-on-accent hover:bg-accent-strong disabled:opacity-40"
          >
            {busy ? "Saving…" : "Use my angle measurements"}
          </button>
        </>
      )}
      {error && <p className="text-bad">{error}</p>}
    </div>
  );
}
