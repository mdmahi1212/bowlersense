"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError, api, type SessionEvent } from "./api";

/**
 * Live session status: Server-Sent Events from the API, falling back to polling every 2 s if
 * the stream fails. Stops once the session is done or failed, calling `onFinish` once. A
 * deleted session ends the stream too, but `onFinish` is not called: there is nothing to
 * re-fetch.
 */
export function useSessionStatus(
  id: string,
  initial: SessionEvent | null,
  onFinish?: () => void,
): SessionEvent | null {
  const [event, setEvent] = useState<SessionEvent | null>(initial);
  const finished =
    event?.status === "done" || event?.status === "failed" || event?.status === "deleted";
  const finishRef = useRef(onFinish);
  useEffect(() => {
    finishRef.current = onFinish;
  });

  useEffect(() => {
    if (finished) return;
    let closed = false;
    let timer: ReturnType<typeof setInterval> | null = null;
    let source: EventSource | null = null;
    const update = (e: SessionEvent) => {
      if (closed) return;
      setEvent(e);
      if (e.status === "done" || e.status === "failed" || e.status === "deleted") {
        closed = true;
        source?.close();
        if (timer) clearInterval(timer);
        if (e.status !== "deleted") finishRef.current?.();
      }
    };
    const deleted = () =>
      update({ status: "deleted", progress: 0, stage: null, attempts: 0, error: null });
    const poll = () => {
      api
        .session(id)
        .then((s) => {
          update({
            status: s.session.status,
            progress: s.job?.progress ?? 0,
            stage: s.job?.stage ?? null,
            attempts: s.job?.attempts ?? 0,
            error: s.session.error,
          });
        })
        .catch((err: unknown) => {
          // a deleted session answers 404; anything else keeps polling
          if (err instanceof ApiError && err.status === 404) deleted();
        });
    };
    const startPolling = () => {
      if (!timer) timer = setInterval(poll, 2000);
    };
    if (typeof EventSource !== "undefined") {
      source = new EventSource(api.eventsUrl(id));
      source.onmessage = (msg) => {
        try {
          update(JSON.parse(msg.data) as SessionEvent);
        } catch {
          startPolling();
        }
      };
      // the API sends deletion as a *named* event, which `onmessage` never receives
      source.addEventListener("deleted", deleted);
      source.onerror = () => {
        source?.close();
        source = null;
        startPolling();
      };
    } else {
      startPolling();
    }
    return () => {
      closed = true;
      source?.close();
      if (timer) clearInterval(timer);
    };
  }, [id, finished]);

  return event;
}
