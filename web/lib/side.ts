import type { Side } from "@/components/studio/SyncCompare";
import { api, fileUrl } from "./api";
import { frameIndex } from "./pose";
import type { PoseSequence } from "./types";
import { cleanName } from "./utils";

/** A delivery with its skeleton and a readable label, ready for side-by-side playback. */
export async function loadSide(id: string): Promise<Side> {
  const out = await api.delivery(id);
  const [pose, session] = await Promise.all([
    fetch(fileUrl(out.pose)).then((r) =>
      r.ok
        ? (r.json() as Promise<PoseSequence>)
        : Promise.reject(new Error(`skeleton ${r.status}`)),
    ),
    api.session(out.session_id),
  ]);
  return {
    out,
    frames: frameIndex(pose),
    label: `${cleanName(session.session.original_name)} · ball ${out.delivery.delivery_idx + 1}`,
  };
}
