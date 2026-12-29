import type {
  ColabState,
  ColabStatusEvent,
  ExportResponse,
  JobDetail,
  JobLogEvent,
  JobParams,
  JobsListResponse,
  JobSummary,
  LandmarksPayload,
  PixelExportResponse,
  PixelRenderParams,
  SystemInfo,
} from './types';

async function readError(res: Response): Promise<string> {
  const contentType = res.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      const data = (await res.json()) as { error?: string; detail?: string; message?: string };
      return data.error || data.detail || data.message || `Request failed (${res.status})`;
    } catch {
      return `Request failed (${res.status})`;
    }
  }
  try {
    const text = await res.text();
    return text.trim() || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    throw new Error(await readError(res));
  }
  return (await res.json()) as T;
}

export async function getSystem(): Promise<SystemInfo> {
  return fetchJson<SystemInfo>('/api/system');
}

export async function colabControl(
  action: 'up' | 'down' | 'status',
  gpu?: string,
): Promise<ColabState & { ok?: boolean; error?: string }> {
  return fetchJson('/api/colab', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(gpu ? { action, gpu } : { action }),
  });
}

export async function listJobs(): Promise<JobsListResponse> {
  return fetchJson<JobsListResponse>('/api/jobs');
}

export async function getJob(runId: string): Promise<JobDetail> {
  return fetchJson<JobDetail>(`/api/jobs/${encodeURIComponent(runId)}`);
}

export async function createJob(file: File, assetName: string, params: JobParams): Promise<JobSummary> {
  const form = new FormData();
  form.append('file', file);
  form.append('asset_name', assetName);
  form.append('params', JSON.stringify(params));
  return fetchJson<JobSummary>('/api/jobs', {
    method: 'POST',
    body: form,
  });
}

export async function resumeJob(
  runId: string,
  fromStage: string,
  params: JobParams,
  landmarks?: LandmarksPayload | null,
): Promise<JobSummary> {
  const payload: Record<string, unknown> = {
    from_stage: fromStage,
    params,
  };
  if (landmarks) {
    payload.landmarks = landmarks;
  }
  return fetchJson<JobSummary>(`/api/jobs/${encodeURIComponent(runId)}/resume`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function exportToGodot(runId: string, destPath: string): Promise<ExportResponse> {
  return fetchJson<ExportResponse>(`/api/jobs/${encodeURIComponent(runId)}/export-to-godot`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dest_path: destPath }),
  });
}

export async function renderPixelSheet(
  runId: string,
  params: PixelRenderParams,
): Promise<JobSummary> {
  return fetchJson<JobSummary>(`/api/jobs/${encodeURIComponent(runId)}/pixel`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      size: params.size,
      view: params.view,
      pitch: params.pitch,
      dirs: params.dirs,
      palette: params.palette,
      outline: params.outline,
      dither: params.dither,
      anims: params.anims,
      fps: params.fps,
    }),
  });
}

export async function exportPixelToGodot(
  runId: string,
  destDir: string,
): Promise<PixelExportResponse> {
  return fetchJson<PixelExportResponse>(
    `/api/jobs/${encodeURIComponent(runId)}/export-pixel-to-godot`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dest_dir: destDir }),
    },
  );
}

export async function deleteJob(runId: string, deleteFiles = true): Promise<{ ok: boolean }> {
  const qs = deleteFiles ? '?delete_files=1' : '';
  return fetchJson<{ ok: boolean }>(`/api/jobs/${encodeURIComponent(runId)}${qs}`, {
    method: 'DELETE',
  });
}

export interface EventHandlers {
  onJobUpdated?: (job: JobSummary) => void;
  onJobLog?: (entry: JobLogEvent) => void;
  onJobDeleted?: (runId: string) => void;
  onColabStatus?: (status: ColabStatusEvent) => void;
  onConnectionChange?: (connected: boolean) => void;
}

export function connectEvents(handlers: EventHandlers): () => void {
  let closed = false;
  let source: EventSource | null = null;
  let retryTimer: number | null = null;
  let retryMs = 1000;

  const open = () => {
    if (closed) return;
    source = new EventSource('/api/events');

    source.onopen = () => {
      retryMs = 1000;
      handlers.onConnectionChange?.(true);
    };

    source.onerror = () => {
      handlers.onConnectionChange?.(false);
      source?.close();
      source = null;
      if (!closed) {
        retryTimer = window.setTimeout(open, retryMs);
        retryMs = Math.min(10000, Math.floor(retryMs * 1.6));
      }
    };

    source.addEventListener('job_updated', (ev) => {
      try {
        const job = JSON.parse((ev as MessageEvent<string>).data) as JobSummary;
        handlers.onJobUpdated?.(job);
      } catch {
        // Ignore malformed event payloads.
      }
    });

    source.addEventListener('job_log', (ev) => {
      try {
        const entry = JSON.parse((ev as MessageEvent<string>).data) as JobLogEvent;
        handlers.onJobLog?.(entry);
      } catch {
        // Ignore malformed event payloads.
      }
    });

    source.addEventListener('job_deleted', (ev) => {
      try {
        const payload = JSON.parse((ev as MessageEvent<string>).data) as { run_id?: string };
        if (payload.run_id) handlers.onJobDeleted?.(payload.run_id);
      } catch {
        // Ignore malformed event payloads.
      }
    });

    source.addEventListener('colab_status', (ev) => {
      try {
        const status = JSON.parse((ev as MessageEvent<string>).data) as ColabStatusEvent;
        handlers.onColabStatus?.(status);
      } catch {
        // Ignore malformed event payloads.
      }
    });
  };

  open();

  return () => {
    closed = true;
    if (retryTimer !== null) window.clearTimeout(retryTimer);
    source?.close();
    source = null;
  };
}
