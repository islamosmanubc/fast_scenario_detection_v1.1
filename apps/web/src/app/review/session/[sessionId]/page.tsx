"use client";

import Image from "next/image";
import { useEffect, useMemo, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import { PageShell } from "@/components/page-shell";
import { fetchProcessingSession, videoThumbnailUrl } from "@/lib/api-client";
import type { ProcessingSessionRecord } from "@fast-scenario/schemas";

function statusBadgeClass(status: string): string {
  if (status === "completed") {
    return "bg-emerald-100 text-emerald-800";
  }
  if (status === "processing") {
    return "bg-sky-100 text-sky-800";
  }
  if (status === "failed") {
    return "bg-rose-100 text-rose-800";
  }
  if (status === "partial") {
    return "bg-amber-100 text-amber-800";
  }
  return "bg-slate-100 text-slate-700";
}

export default function ProcessingSessionReviewPage() {
  const params = useParams<{ sessionId: string }>();
  const router = useRouter();
  const sessionId = params.sessionId;
  const [session, setSession] = useState<ProcessingSessionRecord | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setInterval> | null = null;

    const load = async () => {
      try {
        const data = await fetchProcessingSession(sessionId);
        if (cancelled) {
          return;
        }
        setSession(data);
        if (data.status === "completed" || data.status === "partial" || data.status === "failed") {
          if (timer) {
            clearInterval(timer);
          }
        }
      } catch (loadError) {
        if (!cancelled) {
          setError((loadError as Error).message);
        }
        if (timer) {
          clearInterval(timer);
        }
      }
    };

    void load();
    timer = setInterval(() => {
      void load();
    }, 2000);

    return () => {
      cancelled = true;
      if (timer) {
        clearInterval(timer);
      }
    };
  }, [sessionId]);

  const orderedItems = useMemo(() => {
    const items = session?.items ?? [];
    const statusRank: Record<string, number> = {
      processing: 0,
      queued: 1,
      completed: 2,
      failed: 3,
    };
    return [...items].sort((left, right) => {
      const rankDiff = (statusRank[left.status] ?? 99) - (statusRank[right.status] ?? 99);
      if (rankDiff !== 0) {
        return rankDiff;
      }
      return (left.relative_path ?? left.source_filename).localeCompare(right.relative_path ?? right.source_filename);
    });
  }, [session]);

  return (
    <PageShell title="Folder Review">
      {error ? <p className="text-sm text-red-600">{error}</p> : null}

      {session ? (
        <>
          <div className="rounded border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-lg font-semibold text-slate-900">{session.display_name}</p>
                <p className="text-sm text-slate-600">
                  {session.completed_videos}/{session.total_videos} videos completed
                </p>
              </div>
              <span className={`rounded-full px-3 py-1 text-sm font-medium ${statusBadgeClass(session.status)}`}>
                {session.status}
              </span>
            </div>

            <div className="mt-4 grid gap-3 md:grid-cols-5">
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Overall Progress</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{Math.round(session.progress_pct)}%</p>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Completed</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{session.completed_videos}</p>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Active</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{session.processing_videos}</p>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Queued</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{session.queued_videos}</p>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Failed</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{session.failed_videos}</p>
              </div>
            </div>

            <div className="mt-4">
              <div className="flex items-center justify-between text-sm text-slate-700">
                <span>{session.message ?? "Folder session is processing."}</span>
                <span>{Math.round(session.progress_pct)}%</span>
              </div>
              <div className="mt-2 h-3 rounded-full bg-slate-200">
                <div className="h-3 rounded-full bg-sky-600" style={{ width: `${session.progress_pct}%` }} />
              </div>
            </div>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {orderedItems.map((item) => (
              <div key={item.video_id} className="overflow-hidden rounded border border-slate-200 bg-white">
                <div className="aspect-video bg-slate-100">
                  {item.has_thumbnail_asset ? (
                    <Image
                      className="h-full w-full object-cover"
                      src={videoThumbnailUrl(item.video_id)}
                      alt={`${item.source_filename} first frame`}
                      width={1280}
                      height={720}
                      unoptimized
                    />
                  ) : (
                    <div className="flex h-full items-center justify-center text-sm text-slate-500">
                      Thumbnail not available yet
                    </div>
                  )}
                </div>
                <div className="p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="font-medium text-slate-900">{item.source_filename}</p>
                      {item.relative_path ? <p className="text-xs text-slate-500">{item.relative_path}</p> : null}
                    </div>
                    <span className={`rounded-full px-2 py-1 text-xs font-medium ${statusBadgeClass(item.status)}`}>
                      {item.status}
                    </span>
                  </div>

                  <div className="mt-3">
                    <div className="flex items-center justify-between text-xs text-slate-600">
                      <span>{item.message ?? "Waiting..."}</span>
                      <span>{Math.round(item.progress_pct ?? 0)}%</span>
                    </div>
                    <div className="mt-2 h-2 rounded-full bg-slate-100">
                      <div className="h-2 rounded-full bg-sky-500" style={{ width: `${item.progress_pct ?? 0}%` }} />
                    </div>
                  </div>

                  <div className="mt-4">
                    <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Top Detected Scenarios</p>
                    {item.major_events.length > 0 ? (
                      <ul className="mt-2 space-y-2">
                        {item.major_events.slice(0, 5).map((event) => (
                          <li key={event.event_id} className="rounded border border-slate-100 bg-slate-50 p-2">
                            <div className="flex items-center justify-between gap-3">
                              <span className="text-sm font-medium text-slate-900">{event.event_type}</span>
                              <span className="text-xs text-slate-600">{event.severity}</span>
                            </div>
                            <p className="mt-1 text-xs text-slate-600">{event.summary}</p>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="mt-2 text-sm text-slate-500">Major scenarios will appear after processing completes.</p>
                    )}
                  </div>

                  <div className="mt-4 flex gap-2">
                    <button
                      className="rounded border border-slate-300 px-3 py-2 text-sm disabled:cursor-not-allowed disabled:opacity-50"
                      type="button"
                      disabled={item.status !== "completed"}
                      onClick={() => router.push(`/review/${item.video_id}`)}
                    >
                      Open Review
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </>
      ) : (
        <div className="rounded border border-slate-200 bg-white p-4 text-sm text-slate-600">Loading folder session...</div>
      )}
    </PageShell>
  );
}
