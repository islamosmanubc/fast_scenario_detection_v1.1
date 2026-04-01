import { PageShell } from "@/components/page-shell";

export default function SearchPage() {
  return (
    <PageShell title="Search">
      <p className="text-sm text-slate-700">
        Search by natural language or exact tags will be added in Milestone 5.
      </p>
      <div className="mt-4 flex gap-2">
        <input
          className="w-full rounded border border-slate-300 px-3 py-2"
          placeholder="tailgating near pedestrians"
          type="text"
        />
        <button className="rounded bg-slate-900 px-4 py-2 text-white" type="button">
          Search
        </button>
      </div>
    </PageShell>
  );
}
