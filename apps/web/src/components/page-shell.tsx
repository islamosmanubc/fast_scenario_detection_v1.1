import Link from "next/link";
import type { ReactNode } from "react";

export function PageShell({ title, children }: { title: string; children: ReactNode }) {
  return (
    <main className="mx-auto min-h-screen max-w-4xl px-6 py-10">
      <nav className="mb-8 flex gap-4 text-sm text-slate-700">
        <Link href="/">Home</Link>
        <Link href="/upload">Upload</Link>
        <Link href="/search">Search</Link>
      </nav>
      <h1 className="text-2xl font-semibold text-slate-900">{title}</h1>
      <section className="mt-4">{children}</section>
    </main>
  );
}
