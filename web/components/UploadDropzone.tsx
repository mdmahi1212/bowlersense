"use client";

import { useRef, useState, type DragEvent } from "react";
import { Icon } from "@/components/ui/Icon";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/useAsync";
import { cn } from "@/lib/utils";

const ACCEPT =
  ".mp4,.mov,.avi,.webm,.jpg,.jpeg,.png,video/mp4,video/quicktime,video/x-msvideo,video/webm,image/jpeg,image/png";
const EXTENSIONS = [".mp4", ".mov", ".avi", ".webm", ".jpg", ".jpeg", ".png"];

/** True for the photo types that go to image mode. */
export const isImage = (f: File): boolean => /\.(jpe?g|png)$/i.test(f.name);

/** Drag-and-drop (or click) video picker; rejects other file types before uploading. */
export function UploadDropzone({
  file,
  onFile,
  onFiles,
  disabled,
}: {
  file: File | null;
  onFile: (file: File | null, error?: string) => void;
  /** Several videos dropped at once (batch upload). */
  onFiles?: (files: File[]) => void;
  disabled?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  // the most recent finished analysis plays behind the drop zone: real output, not an illustration
  const last = useAsync(
    () => api.sessions().then((l) => l.find((s) => s.status === "done") ?? null),
    [],
  );
  const [reelOk, setReelOk] = useState(true);
  const reel = last.data && reelOk ? api.reelUrl(last.data.id) : null;

  function pick(f: File | undefined) {
    if (!f) return;
    const ok = EXTENSIONS.some((e) => f.name.toLowerCase().endsWith(e));
    onFile(
      ok ? f : null,
      ok ? undefined : `${f.name} isn't supported. Use MP4, MOV, AVI, JPG or PNG.`,
    );
  }

  function pickMany(list: FileList | null) {
    const all = Array.from(list ?? []);
    const videos = all.filter(
      (f) => !isImage(f) && EXTENSIONS.some((e) => f.name.toLowerCase().endsWith(e)),
    );
    if (all.length > 1 && onFiles) {
      if (videos.length < all.length)
        onFile(null, "Batch upload takes videos only (MP4, MOV, AVI).");
      if (videos.length) onFiles(videos);
    } else pick(all[0]);
  }

  function drop(e: DragEvent) {
    e.preventDefault();
    setOver(false);
    if (!disabled) pickMany(e.dataTransfer.files);
  }

  return (
    <div
      role="button"
      tabIndex={0}
      aria-label="Choose a bowling video or photo to upload"
      aria-disabled={disabled}
      onClick={() => !disabled && input.current?.click()}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !disabled) {
          e.preventDefault();
          input.current?.click();
        }
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={cn(
        "hud-frame group relative isolate flex min-h-[300px] cursor-pointer flex-col justify-end overflow-hidden rounded-[20px] border bg-plate p-7 text-[#f2eee4] transition-all duration-300",
        over
          ? "scale-[1.01] border-accent shadow-[0_0_0_4px_color-mix(in_srgb,var(--accent)_25%,transparent)]"
          : "border-border hover:border-border-strong",
        disabled && "cursor-not-allowed opacity-60",
      )}
    >
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="hidden"
        data-testid="video-input"
        multiple={Boolean(onFiles)}
        onChange={(e) => pickMany(e.target.files)}
      />
      {reel && (
        <video
          src={reel}
          autoPlay
          muted
          loop
          playsInline
          onError={() => setReelOk(false)}
          className="absolute inset-0 -z-10 h-full w-full object-cover opacity-45 transition-opacity duration-500 group-hover:opacity-60"
        />
      )}
      <div className="absolute inset-0 -z-10 bg-gradient-to-t from-[#050807] via-[#050807]/70 to-[#050807]/20" />
      {reel && last.data && (
        <p className="absolute right-5 top-5 rounded-md border border-[#c8f04a]/50 bg-[#0d1714]/80 px-2.5 py-1 font-mono text-[10.5px] uppercase tracking-[0.14em] text-[#c8f04a]">
          Last analysis · real output
        </p>
      )}
      <span
        className={cn(
          "mb-5 grid h-12 w-12 place-items-center rounded-2xl bg-[#c8f04a] text-[#0d1714] transition-transform duration-300",
          over ? "-translate-y-1 scale-110" : "group-hover:-translate-y-0.5",
        )}
      >
        <Icon name="upload" size={22} />
      </span>
      {file ? (
        <>
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[#c8f04a]">Ready</p>
          <p className="mt-2 break-all font-heading text-2xl">{file.name}</p>
          <p className="mt-2 text-sm text-[#f2eee4]/65">
            {(file.size / 1024 / 1024).toFixed(1)} MB · click to choose another
          </p>
        </>
      ) : (
        <>
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[#c8f04a]">
            Step one
          </p>
          <p className="mt-2 max-w-xl font-heading text-[28px] leading-tight">
            Drop a bowling video here, or click to choose one.
          </p>
          <p className="mt-3 max-w-xl text-sm text-[#f2eee4]/65">
            MP4, MOV or AVI up to 500 MB, or several at once to queue them. A JPG or PNG gives a
            single-frame posture check.
          </p>
        </>
      )}
    </div>
  );
}
