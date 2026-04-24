import Link from "next/link";
import type { ReactNode } from "react";

const PROCESSED_VIDEOS_SESSION_HREF = "/review/session/56b93c7f-d84d-42e0-9aad-b44f97c8f793";

export function PageShell({
  title,
  children,
  maxWidthClassName = "max-w-4xl",
}: {
  title: string;
  children: ReactNode;
  maxWidthClassName?: string;
}) {
  return (
    <main className={`mx-auto min-h-screen px-6 py-10 ${maxWidthClassName}`}>
      <nav className="mb-8 flex gap-4 text-sm text-slate-700">
        <Link href="/">Home</Link>
        <Link href="/upload">Upload</Link>
        <Link href="/search">Search</Link>
        <Link href="/visualization">Visualization</Link>
        <Link href={PROCESSED_VIDEOS_SESSION_HREF}>Processed Videos</Link>
      </nav>
      <h1 className="text-2xl font-semibold text-slate-900">{title}</h1>
      <section className="mt-4">{children}</section>
    </main>
  );
}
