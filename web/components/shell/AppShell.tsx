"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { Icon, type IconName } from "@/components/ui/Icon";
import { api } from "@/lib/api";
import type { SessionOut } from "@/lib/types";
import { cleanName, cn } from "@/lib/utils";

type Item = [href: string, label: string, icon: IconName];

const GROUPS: [string, Item[]][] = [
  [
    "Analyse",
    [
      ["/dashboard", "Dashboard", "dashboard"],
      ["/", "New analysis", "upload"],
      ["/sessions", "Sessions", "sessions"],
      ["/compare", "Compare", "compare"],
    ],
  ],
  [
    "Athletes",
    [
      ["/bowlers", "Bowlers", "bowler"],
      ["/team", "Team", "team"],
    ],
  ],
  [
    "System",
    [
      ["/models", "Models", "models"],
      ["/reports", "Reports", "reports"],
      ["/settings", "Settings", "settings"],
    ],
  ],
];

const CRUMBS: [RegExp, string[]][] = [
  [/^\/$/, ["New analysis"]],
  [/^\/dashboard/, ["Dashboard"]],
  [/^\/sessions\/compare/, ["Sessions", "Compare two"]],
  [/^\/sessions\/[^/]+/, ["Sessions", "Session"]],
  [/^\/sessions/, ["Sessions"]],
  [/^\/deliveries\/[^/]+\/vs/, ["Sessions", "Delivery", "Versus"]],
  [/^\/deliveries/, ["Sessions", "Delivery"]],
  [/^\/compare\/reference/, ["Compare", "Reference action"]],
  [/^\/compare/, ["Compare"]],
  [/^\/bowlers/, ["Bowlers"]],
  [/^\/team/, ["Team"]],
  [/^\/models/, ["Models"]],
  [/^\/reports/, ["Reports"]],
  [/^\/settings/, ["Settings"]],
  [/^\/evaluation/, ["Models", "Evaluation"]],
];

function active(path: string, href: string): boolean {
  if (href === "/") return path === "/";
  if (href === "/sessions") return path.startsWith("/sessions") || path.startsWith("/deliveries");
  if (href === "/models") return path.startsWith("/models") || path.startsWith("/evaluation");
  return path.startsWith(href);
}

type Health = { api: boolean; gpu: boolean };

/** App frame: grouped sidebar, top bar (breadcrumb, search, theme) and a live analysis dock. */
export function AppShell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const [health, setHealth] = useState<Health | null>(null);
  const [open, setOpen] = useState(false);
  const [pinnedRail, setPinnedRail] = useState(false);
  useEffect(() => {
    try {
      setPinnedRail(localStorage.getItem("bowlsense-rail") === "1"); // eslint-disable-line react-hooks/set-state-in-effect
    } catch {
      /* private window */
    }
  }, []);
  // the Video Lab needs the width, so delivery pages use the icon rail unless expanded there
  const [labExpanded, setLabExpanded] = useState(false);
  const lab = path.startsWith("/deliveries");
  const rail = pinnedRail || (lab && !labExpanded);
  function toggleRail() {
    if (lab && !pinnedRail) return setLabExpanded(!labExpanded);
    const next = !pinnedRail;
    setPinnedRail(next);
    if (lab) setLabExpanded(!next);
    try {
      localStorage.setItem("bowlsense-rail", next ? "1" : "0");
    } catch {
      /* private window */
    }
  }
  useEffect(() => {
    let live = true;
    const ping = () =>
      api.health().then(
        (h) => live && setHealth({ api: true, gpu: Boolean(h.gpu.torch_cuda && h.gpu.enabled) }),
        () => live && setHealth({ api: false, gpu: false }),
      );
    void ping();
    const t = setInterval(ping, 15000);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, []);
  useEffect(() => setOpen(false), [path]); // eslint-disable-line react-hooks/set-state-in-effect
  useReveal(path);

  return (
    <div
      className={cn(
        "min-h-screen lg:grid lg:transition-[grid-template-columns] lg:duration-300",
        rail ? "lg:grid-cols-[84px_minmax(0,1fr)]" : "lg:grid-cols-[260px_minmax(0,1fr)]",
      )}
    >
      <div
        className={cn(
          "fixed inset-0 z-40 bg-black/50 backdrop-blur-sm transition-opacity lg:hidden",
          open ? "opacity-100" : "pointer-events-none opacity-0",
        )}
        onClick={() => setOpen(false)}
        aria-hidden="true"
      />
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-50 w-[260px] p-3 transition-transform duration-300 lg:sticky lg:top-0 lg:h-screen lg:w-auto lg:translate-x-0",
          open ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <Sidebar
          path={path}
          health={health}
          rail={rail && !open}
          onRail={toggleRail}
          onClose={() => setOpen(false)}
        />
      </aside>
      <div className="flex min-h-screen min-w-0 flex-col">
        <TopBar path={path} onMenu={() => setOpen(true)} />
        <main id="main" className="mx-auto w-full max-w-[1440px] flex-1 px-5 pb-28 pt-4 md:px-8">
          {children}
        </main>
        <footer className="mx-auto w-full max-w-[1440px] px-5 pb-6 md:px-8">
          <p className="border-t border-border pt-4 text-xs text-muted">
            Everything runs on this computer. Legality is 2D video screening, not the ICC 3D test.
            Injury risk is a rule-based estimate, not medical advice.
          </p>
        </footer>
        <RunningDock path={path} rail={rail} />
      </div>
    </div>
  );
}

function Sidebar({
  path,
  health,
  rail,
  onRail,
  onClose,
}: {
  path: string;
  health: Health | null;
  rail: boolean;
  onRail: () => void;
  onClose: () => void;
}) {
  return (
    <div className="panel flex h-full flex-col overflow-y-auto overflow-x-hidden rounded-[20px] p-3">
      <div
        className={cn(
          "flex items-center justify-between pb-5 pt-2",
          rail ? "flex-col gap-3 px-0" : "px-2",
        )}
      >
        <Link href="/dashboard" className="flex items-center gap-3" aria-label="BowlSense home">
          <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-accent text-on-accent">
            <Icon name="ball" size={20} />
          </span>
          <span className={cn("leading-tight", rail && "lg:hidden")}>
            <span className="block font-heading text-[17px]">
              Bowl<span className="text-signal">Sense</span>
            </span>
            <span className="block text-[11px] text-muted">Bowling biomechanics lab</span>
          </span>
        </Link>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-muted hover:bg-surface-2 hover:text-foreground lg:hidden"
          aria-label="Close menu"
        >
          <Icon name="close" />
        </button>
        <button
          type="button"
          onClick={onRail}
          className="hidden rounded-lg p-1.5 text-muted hover:bg-surface-2 hover:text-foreground lg:block"
          aria-label={rail ? "Expand the menu" : "Collapse the menu to icons"}
          title={rail ? "Expand the menu" : "Collapse the menu"}
        >
          <Icon name="rail" size={17} />
        </button>
      </div>
      <nav aria-label="Main" className="flex-1 space-y-5">
        {GROUPS.map(([group, items]) => (
          <div key={group}>
            <p className={cn("kicker px-3 pb-1.5", rail && "lg:sr-only")}>{group}</p>
            <ul className="space-y-0.5">
              {items.map(([href, label, icon]) => {
                const on = active(path, href);
                return (
                  <li key={href}>
                    <Link
                      href={href}
                      aria-current={on ? "page" : undefined}
                      title={rail ? label : undefined}
                      className={cn(
                        "group flex items-center gap-3 rounded-xl px-3 py-2 text-[14px] transition-all duration-200",
                        rail && "lg:justify-center lg:px-0 lg:py-2.5",
                        on
                          ? "bg-surface-2 text-foreground shadow-[inset_0_0_0_1px_var(--border-strong)]"
                          : "text-muted hover:bg-surface-2/60 hover:text-foreground",
                      )}
                    >
                      <Icon
                        name={icon}
                        className={cn(
                          "shrink-0 transition-colors",
                          on ? "text-accent" : "group-hover:text-foreground",
                        )}
                      />
                      <span className={cn("flex-1", rail && "lg:sr-only")}>{label}</span>
                      <Icon
                        name="chevron"
                        size={14}
                        className={cn(
                          "transition-all duration-200",
                          rail && "lg:hidden",
                          on
                            ? "opacity-70"
                            : "-translate-x-1 opacity-0 group-hover:translate-x-0 group-hover:opacity-50",
                        )}
                      />
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>
      <EngineCard health={health} rail={rail} />
    </div>
  );
}

function EngineCard({ health, rail }: { health: Health | null; rail: boolean }) {
  const up = health?.api;
  if (rail)
    return (
      <div
        className="mt-5 hidden justify-center py-3 lg:flex"
        title={up ? "Engine online" : "Engine offline: start it with python run.py"}
        aria-live="polite"
      >
        {up ? (
          <span className="live-dot" />
        ) : (
          <span className={cn("h-[7px] w-[7px] rounded-full", health ? "bg-bad" : "bg-muted")} />
        )}
        <span className="sr-only">{up ? "Engine online" : "Engine offline"}</span>
      </div>
    );
  return (
    <div
      className={cn(
        "mt-5 rounded-2xl border p-4",
        health === null
          ? "border-border bg-surface-2/50"
          : up
            ? "border-accent/25 bg-accent/[0.06]"
            : "border-bad/40 bg-bad/10",
      )}
      aria-live="polite"
    >
      <div className="flex items-center gap-2">
        {up ? (
          <span className="live-dot" />
        ) : (
          <span className={cn("h-[7px] w-[7px] rounded-full", health ? "bg-bad" : "bg-muted")} />
        )}
        <p className="text-sm font-medium">
          {health === null ? "Connecting…" : up ? "Engine online" : "Engine offline"}
        </p>
      </div>
      <p className="mt-1.5 text-xs leading-relaxed text-muted">
        {health === null
          ? "Looking for the local analysis engine."
          : up
            ? `${health.gpu ? "GPU" : "CPU"} · runs fully offline on 127.0.0.1`
            : "Start it with python run.py"}
      </p>
    </div>
  );
}

function TopBar({ path, onMenu }: { path: string; onMenu: () => void }) {
  const router = useRouter();
  const input = useRef<HTMLInputElement>(null);
  const crumbs = CRUMBS.find(([re]) => re.test(path))?.[1] ?? [];
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        input.current?.focus();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  function search(e: FormEvent) {
    e.preventDefault();
    const q = input.current?.value.trim() ?? "";
    router.push(q ? `/sessions?q=${encodeURIComponent(q)}` : "/sessions");
  }
  return (
    <header className="sticky top-0 z-30 border-b border-border/70 bg-background/75 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-[1440px] items-center gap-3 px-5 md:px-8">
        <button
          type="button"
          onClick={onMenu}
          className="-ml-1 rounded-lg p-2 text-muted hover:bg-surface-2 hover:text-foreground lg:hidden"
          aria-label="Open menu"
        >
          <Icon name="menu" />
        </button>
        <nav aria-label="Breadcrumb" className="hidden min-w-0 items-center gap-2 text-sm sm:flex">
          <span className="text-muted">BowlSense</span>
          {crumbs.map((c, i) => (
            <span key={c + i} className="flex items-center gap-2">
              <Icon name="chevron" size={13} className="text-muted/70" />
              <span className={i === crumbs.length - 1 ? "text-foreground" : "text-muted"}>
                {c}
              </span>
            </span>
          ))}
        </nav>
        <form onSubmit={search} className="ml-auto hidden md:block" role="search">
          <label className="flex w-72 items-center gap-2 rounded-full border border-border bg-surface/70 px-3.5 py-1.5 text-sm transition-colors focus-within:border-accent/60">
            <Icon name="search" size={16} className="text-muted" />
            <input
              ref={input}
              placeholder="Search sessions…"
              aria-label="Search sessions"
              className="min-w-0 flex-1 bg-transparent outline-none placeholder:text-muted"
            />
            <kbd className="rounded-md border border-border px-1.5 font-mono text-[10px] text-muted">
              Ctrl K
            </kbd>
          </label>
        </form>
        <ThemeToggle />
        <Link
          href="/"
          className="hidden items-center gap-2 rounded-full bg-accent px-4 py-2 text-sm font-medium text-on-accent transition-transform hover:-translate-y-px hover:bg-accent-strong sm:inline-flex"
        >
          <Icon name="plus" size={16} />
          New analysis
        </Link>
      </div>
    </header>
  );
}

/** Floating bar for the analysis that is running now (like a media player's now-playing bar). */
function RunningDock({ path, rail }: { path: string; rail: boolean }) {
  const [run, setRun] = useState<SessionOut | null>(null);
  useEffect(() => {
    let live = true;
    const poll = async () => {
      try {
        const list = await api.sessions();
        const busy = list.find((s) => s.status === "processing" || s.status === "queued");
        if (!busy) return live && setRun(null);
        const out = await api.session(busy.id);
        if (live) setRun(out);
      } catch {
        if (live) setRun(null);
      }
    };
    void poll();
    const t = setInterval(poll, 3000);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, []);
  if (!run || path === `/sessions/${run.session.id}`) return null;
  const pct = Math.round((run.job?.progress ?? 0) * 100);
  return (
    <div
      className={cn(
        "pointer-events-none fixed inset-x-0 bottom-4 z-30 flex justify-center px-4",
        rail ? "lg:pl-[84px]" : "lg:pl-[260px]",
      )}
    >
      <Link
        href={`/sessions/${run.session.id}`}
        className="panel rise pointer-events-auto flex w-full max-w-2xl items-center gap-4 rounded-2xl px-4 py-3 hover:border-border-strong"
      >
        <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-accent/15 text-accent">
          <Icon name="pulse" size={20} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-baseline justify-between gap-3 text-sm">
            <span className="truncate font-medium">{cleanName(run.session.original_name)}</span>
            <span className="tabular shrink-0 text-xs text-muted">
              {run.session.status === "queued" ? "queued" : `${pct}%`}
            </span>
          </span>
          <span className="mt-1 block truncate text-xs text-muted">
            {run.job?.stage ?? "Waiting for the engine"}
          </span>
          <span className="mt-2 block h-1 overflow-hidden rounded-full bg-surface-2">
            <span
              className="block h-full rounded-full bg-accent transition-[width] duration-700"
              style={{ width: `${run.session.status === "queued" ? 0 : pct}%` }}
            />
          </span>
        </span>
      </Link>
    </div>
  );
}

/** Fade up every [data-reveal] element as it scrolls into view, including ones added later. */
function useReveal(path: string) {
  useEffect(() => {
    const io = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.setAttribute("data-in", "");
            io.unobserve(e.target);
          }
        }),
      { rootMargin: "0px 0px -6% 0px", threshold: 0.05 },
    );
    const scan = () =>
      document.querySelectorAll("[data-reveal]:not([data-in])").forEach((el) => io.observe(el));
    scan();
    const mo = new MutationObserver(scan);
    mo.observe(document.body, { childList: true, subtree: true });
    return () => {
      io.disconnect();
      mo.disconnect();
    };
  }, [path]);
}

type ViewTransitionDoc = Document & {
  startViewTransition?: (cb: () => void) => { ready: Promise<void> };
};

/** Dark "night nets" (default) or light "paper" theme, switched with a circular reveal from the
 *  button and remembered on this computer. */
function ThemeToggle() {
  const [light, setLight] = useState(false);
  useEffect(() => {
    setLight(document.documentElement.dataset.theme === "light"); // eslint-disable-line react-hooks/set-state-in-effect
  }, []);
  function flip(e: React.MouseEvent<HTMLButtonElement>) {
    const next = !light;
    const apply = () => {
      if (next) document.documentElement.dataset.theme = "light";
      else delete document.documentElement.dataset.theme;
      setLight(next);
    };
    try {
      localStorage.setItem("bowlsense-theme-v2", next ? "light" : "dark");
    } catch {
      /* private window: the choice just isn't remembered */
    }
    const doc = document as ViewTransitionDoc;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!doc.startViewTransition || reduce) return apply();
    const x = e.clientX;
    const y = e.clientY;
    const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    doc.startViewTransition(apply).ready.then(() =>
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
        {
          duration: 650,
          easing: "cubic-bezier(0.7, 0, 0.2, 1)",
          pseudoElement: "::view-transition-new(root)",
        },
      ),
    );
  }
  return (
    <button
      type="button"
      onClick={flip}
      data-tip="below"
      aria-label={light ? "Switch to dark theme" : "Switch to light theme"}
      className="tip ml-auto grid h-9 w-9 place-items-center rounded-full border border-border text-muted transition-colors hover:border-border-strong hover:text-foreground md:ml-0"
    >
      <Icon name={light ? "moon" : "sun"} size={17} />
      <span role="tooltip">{light ? "Dark theme" : "Light theme"}</span>
    </button>
  );
}
