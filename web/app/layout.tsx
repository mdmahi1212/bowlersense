import type { Metadata } from "next";
import { connection } from "next/server";
import type { ReactNode } from "react";
import { AppShell } from "@/components/shell/AppShell";
import "./globals.css";

export const metadata: Metadata = {
  title: "BowlSense",
  description: "Local AI biomechanics lab for cricket bowling",
};

const LOCAL_API = /^http:\/\/(127\.0\.0\.1|localhost):\d{1,5}$/;

/** The API address, read when the page is served (run.py may pick another port). */
function apiUrl(): string {
  const url = (process.env.BOWLSENSE_API_URL ?? "").replace(/\/$/, "");
  return LOCAL_API.test(url) ? url : "http://127.0.0.1:8000";
}

export default async function RootLayout({ children }: { children: ReactNode }) {
  await connection(); // render per request so the API address is read at run time
  return (
    <html lang="en" className="h-full antialiased" suppressHydrationWarning>
      <head>
        <meta name="bowlsense-api" content={apiUrl()} />
        <script
          // apply the saved theme before the first paint (dark is the default)
          dangerouslySetInnerHTML={{
            __html:
              "try{if(localStorage.getItem('bowlsense-theme-v2')==='light')document.documentElement.dataset.theme='light'}catch(e){}",
          }}
        />
      </head>
      <body className="min-h-full">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[60] focus:rounded-lg focus:bg-accent focus:p-2 focus:text-on-accent"
        >
          Skip to content
        </a>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
