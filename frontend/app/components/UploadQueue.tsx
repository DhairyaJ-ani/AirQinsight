'use client';

import React, { useState } from 'react';
import { FileText, Trash2, Play, Eye, Download, X, Sparkles } from 'lucide-react';
import { RasterGrid, UploadedSatelliteFile, UploadResult } from '@/lib/types';
import StatusBadge from './StatusBadge';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** Sends a GeoTIFF to the model; throws with the server's own message. */
export async function sendForProcessing(file: File, output: 'json' | 'tif' = 'json'): Promise<Response> {
  const token = localStorage.getItem('access_token');
  const body = new FormData();
  body.append('file', file);
  const res = await fetch(`${API_BASE}/api/v1/downscale/process?output=${output}`, {
    method: 'POST',
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    body,
  });
  if (res.ok) return res;
  const detail = (await res.json().catch(() => null))?.detail;
  throw new Error(typeof detail === 'string' ? detail : `The server answered HTTP ${res.status}`);
}

const METHOD: Record<UploadResult['method'], string> = {
  model: 'Clouds filled and made finer by the model',
  neighbours: 'Clouds filled from the nearest clear cells (simple fill, no model)',
  clear: 'No clouds to fill',
  none: 'All cloud: nothing to show',
};

interface UploadQueueProps {
  files: UploadedSatelliteFile[];
  onRemoveFile: (id: string) => void;
  onProcessAll: () => void;
  onClearCompleted: () => void;
  isProcessing: boolean;
}

export default function UploadQueue({
  files,
  onRemoveFile,
  onProcessAll,
  onClearCompleted,
  isProcessing,
}: UploadQueueProps) {
  const [selectedFileForInspection, setSelectedFileForInspection] =
    useState<UploadedSatelliteFile | null>(null);

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const completedCount = files.filter((f) => f.status === 'COMPLETED').length;
  const pendingCount = files.filter((f) => f.status !== 'COMPLETED').length;

  return (
    <div className="space-y-4">
      {/* Header and Batch Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-line">
        <div>
          <h3 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
            Dataset Processing Queue
            <span className="text-xs font-mono px-1.5 py-0.2 rounded bg-zinc-800 text-zinc-300">
              {files.length} items
            </span>
          </h3>
          <p className="text-[11px] text-zinc-400">
            {completedCount} completed · {pendingCount} pending model inference
          </p>
        </div>

        <div className="flex items-center gap-2">
          {completedCount > 0 && (
            <button
              onClick={onClearCompleted}
              className="px-2.5 py-1 text-xs text-zinc-400 hover:text-zinc-200 hover:bg-raised rounded border border-transparent hover:border-line-strong transition-colors"
            >
              Clear Completed
            </button>
          )}

          <button
            onClick={onProcessAll}
            disabled={isProcessing || pendingCount === 0}
            className={`px-3.5 py-1.5 rounded text-xs font-medium flex items-center gap-1.5 transition-colors shadow-sm ${
              isProcessing || pendingCount === 0
                ? 'bg-zinc-800 text-zinc-400 cursor-not-allowed border border-zinc-700'
                : 'bg-blue-600 hover:bg-blue-500 text-white'
            }`}
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            {isProcessing ? 'Processing Batch...' : 'Run Cleaning & Downscaling'}
          </button>
        </div>
      </div>

      {/* Empty State */}
      {files.length === 0 && (
        <div className="p-8 text-center bg-surface rounded-lg border border-line text-xs text-zinc-400">
          No files in queue. Drop GeoTIFF rasters or a folder above to start.
        </div>
      )}

      {/* Queue Items List */}
      <div className="space-y-2">
        {files.map((file) => (
          <div
            key={file.id}
            className="p-3 bg-surface border border-line rounded-md flex flex-col gap-2 hover:border-line-strong transition-colors"
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-2.5 min-w-0">
                <div className="w-8 h-8 rounded bg-raised border border-line-strong flex items-center justify-center text-blue-400 shrink-0 mt-0.5">
                  <FileText className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-zinc-200 truncate max-w-md">
                    {file.name}
                  </div>
                    <div className="flex items-center gap-2 text-[11px] text-zinc-400 mt-0.5">
                    <span>{formatFileSize(file.sizeBytes)}</span>
                    <span>•</span>
                    <span className="font-mono uppercase">{file.type || 'RASTER'}</span>
                    {file.result && (
                      <>
                        <span>•</span>
                        <span className="text-emerald-400">{METHOD[file.result.method]}</span>
                      </>
                    )}
                    {file.error && (
                      <>
                        <span>•</span>
                        <span className="text-red-400">{file.error}</span>
                      </>
                    )}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <StatusBadge type="upload" value={file.status} />

                {file.status === 'COMPLETED' && (
                  <button
                    onClick={() => setSelectedFileForInspection(file)}
                    className="px-2.5 py-1 bg-blue-600/20 hover:bg-blue-600/30 text-blue-400 border border-blue-500/40 rounded text-xs font-medium flex items-center gap-1 transition-colors"
                  >
                    <Eye className="w-3.5 h-3.5" />
                    Inspect Result
                  </button>
                )}

                <button
                  onClick={() => onRemoveFile(file.id)}
                  disabled={isProcessing && file.status !== 'COMPLETED'}
                  className="p-1 rounded text-zinc-400 hover:text-red-400 hover:bg-zinc-800 transition-colors disabled:opacity-30"
                  title="Remove"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {/* Progress Bar (Visible while processing) */}
            {file.status !== 'COMPLETED' && file.status !== 'QUEUED' && (
              <div className="w-full bg-raised h-1.5 rounded-full overflow-hidden">
                <div
                  className="bg-blue-500 h-full rounded-full transition-all duration-300"
                  style={{ width: `${file.progressPercent}%` }}
                />
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Model Output Inspection Modal (Side-by-Side Comparison) */}
      {selectedFileForInspection && (
        <InspectionModal
          file={selectedFileForInspection}
          onClose={() => setSelectedFileForInspection(null)}
        />
      )}
    </div>
  );
}

function save(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

const COLOURS = [
  [16, 185, 129],
  [234, 179, 8],
  [249, 115, 22],
  [239, 68, 68],
];

/** A raster as coloured cells from `low` to `high`; hatched where there is no value. */
function GridCanvas({ grid, low, high, label }: { grid: RasterGrid; low: number; high: number; label: string }) {
  const ref = React.useRef<HTMLCanvasElement | null>(null);
  React.useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    const cell = Math.max(1, Math.round(520 / grid.width));
    canvas.width = grid.width * cell;
    canvas.height = grid.height * cell;
    ctx.strokeStyle = '#6b7280';
    grid.values.forEach((value, i) => {
      const x = (i % grid.width) * cell;
      const y = Math.floor(i / grid.width) * cell;
      if (value === null) {
        ctx.fillStyle = '#1f2937';
        ctx.fillRect(x, y, cell, cell);
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + cell, y + cell);
        ctx.stroke();
        return;
      }
      const at = high > low ? Math.min(1, Math.max(0, (value - low) / (high - low))) * (COLOURS.length - 1) : 0;
      const k = Math.min(COLOURS.length - 2, Math.floor(at));
      ctx.fillStyle = `rgb(${COLOURS[k].map((c, j) => Math.round(c + (COLOURS[k + 1][j] - c) * (at - k))).join(',')})`;
      ctx.fillRect(x, y, cell, cell);
    });
  }, [grid, low, high]);
  return <canvas ref={ref} role="img" aria-label={label} className="max-h-72 max-w-full mx-auto rounded" />;
}

function InspectionModal({ file, onClose }: { file: UploadedSatelliteFile; onClose: () => void }) {
  const [error, setError] = useState<string | null>(null);
  const result = file.result;
  if (!result) return null;
  const { raw, filled, fine, scores } = result;
  const best = fine ?? filled;
  const known = [...raw.values, ...(best?.values ?? [])].filter((v): v is number => v !== null);
  const [low, high] = known.reduce(([l, h], v) => [Math.min(l, v), Math.max(h, v)], [Infinity, -Infinity]);
  const units = result.units ?? '(units as in the file)';
  const baseName = file.name.replace(/\.[^/.]+$/, '');

  const downloadTif = async () => {
    setError(null);
    try {
      if (!file._file) throw new Error('The file is no longer loaded: add it again.');
      save(await (await sendForProcessing(file._file, 'tif')).blob(), `${baseName}_${fine ? '250m' : 'filled'}.tif`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The download failed.');
    }
  };
  const downloadCsv = () => {
    const rows = raw.values.map(
      (v, i) => `${i % raw.width},${Math.floor(i / raw.width)},${v ?? ''},${filled?.values[i] ?? ''},${v === null}`,
    );
    save(new Blob([['column,row,as_observed,filled,was_cloudy', ...rows].join('\n')], { type: 'text/csv' }), `${baseName}_cells.csv`);
  };

  const tiles = [
    { label: 'Cloudy cells', value: `${result.cloud_percent}%`, note: METHOD[result.method] },
    {
      label: 'Error of filled cells',
      value: scores ? `± ${scores.cloud_error}` : 'Not tested',
      note: scores ? `${units}, typical; tested on hidden cloud shapes` : 'Only the bundled NO₂ days have a tested model',
    },
    {
      label: 'Grid',
      value: fine ? `${raw.width}×${raw.height} → ${fine.width}×${fine.height}` : `${raw.width}×${raw.height}`,
      note: fine ? `~3.9 km → ~250 m; R² ${scores?.downscaler_r2} on held-out days, checked at ~3.9 km` : 'Not made finer: needs weather and land use for this day',
    },
    { label: 'Time', value: `${(file.seconds ?? 0).toFixed(1)} s`, note: 'Measured for this file; stored model runs are reused' },
  ];

  return (
    <div className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`Result for ${file.name}`}
        className="bg-panel border border-line-strong rounded-xl max-w-5xl w-full max-h-[92vh] flex flex-col shadow-2xl overflow-hidden text-xs"
      >
        <div className="p-4 border-b border-line flex items-center justify-between bg-surface">
          <div className="flex items-center gap-2 min-w-0">
            <Sparkles className="w-4 h-4 text-blue-400 shrink-0" />
            <div className="min-w-0">
              <h3 className="font-semibold text-sm text-zinc-100">Cloud Filling & Downscaling Result</h3>
              <div className="text-[11px] text-zinc-400 font-mono truncate">{file.name}</div>
            </div>
          </div>
          <button
            onClick={onClose}
            aria-label="Close"
            className="p-1.5 text-zinc-400 hover:text-fg rounded-md hover:bg-zinc-800 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            {tiles.map((tile) => (
              <div key={tile.label} className="p-3 rounded-lg bg-surface border border-line">
                <div className="text-[10px] uppercase font-mono text-zinc-400">{tile.label}</div>
                <div className="text-base font-bold font-mono text-zinc-100 mt-0.5">{tile.value}</div>
                <div className="text-[10px] text-zinc-400">{tile.note}</div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-3.5 rounded-lg bg-surface border border-line space-y-2.5">
              <span className="font-semibold text-zinc-200">Your file, as observed</span>
              <GridCanvas grid={raw} low={low} high={high} label="The uploaded raster, cloudy cells hatched" />
              <p className="text-[11px] text-zinc-400">Hatched cells are cloud: the satellite saw nothing there.</p>
            </div>
            <div className="p-3.5 rounded-lg bg-surface border border-blue-500/40 space-y-2.5">
              <span className="font-semibold text-blue-400">{fine ? 'Clouds filled, ~250 m grid' : 'Clouds filled'}</span>
              {best ? (
                <GridCanvas grid={best} low={low} high={high} label="The result" />
              ) : (
                <p className="text-zinc-400">The whole file is cloud, so there is nothing to show.</p>
              )}
              <p className="text-[11px] text-zinc-400">
                {known.length > 0 && `Colours run from ${low.toFixed(0)} (green) to ${high.toFixed(0)} (red) ${units} in both pictures.`}
              </p>
            </div>
          </div>
        </div>

        <div className="p-3.5 border-t border-line bg-surface flex flex-wrap items-center justify-end gap-2">
          {error && (
            <span role="alert" className="text-red-400 mr-auto">
              {error}
            </span>
          )}
          <button
            onClick={downloadTif}
            disabled={!best}
            className="px-3 py-1.5 rounded-lg bg-raised hover:bg-hover border border-line-strong text-zinc-200 text-xs font-medium flex items-center gap-1.5 transition-colors disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5 text-blue-400" />
            Result (.tif)
          </button>
          <button
            onClick={downloadCsv}
            className="px-3 py-1.5 rounded-lg bg-raised hover:bg-hover border border-line-strong text-zinc-200 text-xs font-medium flex items-center gap-1.5 transition-colors"
          >
            <Download className="w-3.5 h-3.5 text-emerald-400" />
            Cells (.csv)
          </button>
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium transition-colors"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
