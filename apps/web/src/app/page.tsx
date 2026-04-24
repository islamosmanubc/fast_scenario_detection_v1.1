import Link from "next/link";
import { PageShell } from "@/components/page-shell";

export default function HomePage() {
  return (
    <PageShell title="Fast Scenario Detection">
      <p className="text-sm text-slate-700">
        Bootstrap environment for Tesla embedded SEI scenario detection and retrieval.
      </p>
      <div className="mt-6 flex flex-wrap gap-3">
        <Link className="rounded bg-slate-900 px-4 py-2 text-white" href="/upload">
          Upload
        </Link>
        <Link className="rounded border border-slate-300 px-4 py-2" href="/visualization">
          Visualization
        </Link>
        <Link className="rounded border border-slate-300 px-4 py-2" href="/search">
          Search
        </Link>
      </div>
    </PageShell>
  );
}
