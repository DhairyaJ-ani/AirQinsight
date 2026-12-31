'use client';

import React, { useState } from 'react';
import { useRouter } from 'next/navigation';
import Sidebar from '../components/Sidebar';
import FileUploader from '../components/FileUploader';
import UploadQueue, { sendForProcessing } from '../components/UploadQueue';
import HistoricalDatasetSelector from '../components/HistoricalDatasetSelector';
import { ShieldCheck, Zap, Sparkles, FolderArchive, Database, UploadCloud } from 'lucide-react';
import { useUploadContext } from '@/lib/upload-context';

export default function UploadPage() {
  const router = useRouter();
  const [activeTab, setActiveTab] = useState<'historical' | 'upload'>('historical');
  const {
    files,
    setFiles,
    addFiles,
    removeFile,
    clearCompleted,
    folderName,
    setFolderName,
  } = useUploadContext();
  const [isProcessing, setIsProcessing] = useState(false);

  // Handle newly selected or dropped files / folders
  const handleFilesSelected = (newFiles: File[]) => {
    if (newFiles.length > 0) {
      // Check if folder upload was used by checking webkitRelativePath
      const firstWithPath = newFiles.find(
        (f) => typeof (f as unknown as { webkitRelativePath?: string }).webkitRelativePath === 'string' &&
               (f as unknown as { webkitRelativePath?: string }).webkitRelativePath!.length > 0
      );
      if (firstWithPath) {
        const relPath = (firstWithPath as unknown as { webkitRelativePath: string }).webkitRelativePath;
        const rootFolder = relPath.split('/')[0];
        if (rootFolder) {
          setFolderName(rootFolder);
        }
      }
    }

    const formatted = newFiles.map((file, idx) => ({
      id: `upload-${Date.now()}-${idx}-${Math.random().toString(36).substr(2, 4)}`,
      name: file.name,
      sizeBytes: file.size,
      type: file.name.split('.').pop()?.toUpperCase() || 'FILE',
      lastModified: file.lastModified,
      status: 'QUEUED' as const,
      progressPercent: 0,
      _file: file,
    }));

    addFiles(formatted);
  };

  const handleRemoveFile = (id: string) => {
    removeFile(id);
  };

  const handleClearCompleted = () => {
    clearCompleted();
  };

  const handleProcessAll = async () => {
    setIsProcessing(true);
    const update = (id: string, change: Partial<(typeof files)[number]>) =>
      setFiles((prev) => prev.map((f) => (f.id === id ? { ...f, ...change } : f)));

    for (const file of files.filter((f) => f.status !== 'COMPLETED' && f._file)) {
      update(file.id, { status: 'CLEANING_MODEL', progressPercent: 50, error: undefined });
      const started = performance.now();
      try {
        const res = await sendForProcessing(file._file!);
        update(file.id, {
          status: 'COMPLETED',
          progressPercent: 100,
          result: await res.json(),
          seconds: (performance.now() - started) / 1000,
        });
      } catch (err) {
        update(file.id, { status: 'FAILED', error: err instanceof Error ? err.message : 'Processing failed' });
      }
    }
    setIsProcessing(false);
  };

  return (
    <div className="flex h-full w-full overflow-hidden bg-core">
      {/* Shared Navigation Sidebar */}
      <Sidebar />

      {/* Main Upload Content Workspace */}
      <main className="flex-1 h-full overflow-y-auto bg-core p-6 lg:p-8 space-y-6">
        {/* Workspace Title & Description */}
        <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-line">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-mono uppercase px-2 py-0.5 rounded bg-blue-500/20 text-blue-400 border border-blue-500/30">
                AI / ML Pipeline Ingestion
              </span>
              <span className="text-xs text-zinc-400 font-mono">
                Sentinel-5P TROPOMI / CPCB Ground Network
              </span>
            </div>
            <h1 className="text-xl font-bold text-zinc-100 mt-1 tracking-tight">
              Satellite Scene Ingestion & Historical Datasets
            </h1>
            <p className="text-xs text-zinc-400 mt-1 max-w-2xl leading-relaxed">
              Explore validated Sentinel-5P historical time-series datasets or ingest custom scenes. The pipeline handles cloud void imputation, multi-pollutant metadata verification, and high-resolution spatial downscaling.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <div className="px-3 py-1.5 rounded bg-surface border border-line text-xs text-zinc-300 flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span>Real model output only</span>
            </div>
          </div>
        </div>

        {/* Mode Navigation Tabs */}
        <div className="flex items-center gap-2 border-b border-line pb-1">
          <button
            onClick={() => setActiveTab('historical')}
            className={`flex items-center gap-2 px-4 py-2.5 rounded-t-lg text-xs font-semibold transition-all cursor-pointer border-b-2 ${
              activeTab === 'historical'
                ? 'border-blue-500 text-blue-400 bg-surface'
                : 'border-transparent text-zinc-400 hover:text-zinc-200 hover:bg-surface'
            }`}
          >
            <Database className="w-4 h-4" />
            <span>Select Bundled Historical Dataset</span>
            <span className="ml-1 text-[10px] px-1.5 py-0.2 rounded bg-blue-500/20 text-blue-300 font-mono">
              111 Days
            </span>
          </button>

          <button
            onClick={() => setActiveTab('upload')}
            className={`flex items-center gap-2 px-4 py-2.5 rounded-t-lg text-xs font-semibold transition-all cursor-pointer border-b-2 ${
              activeTab === 'upload'
                ? 'border-blue-500 text-blue-400 bg-surface'
                : 'border-transparent text-zinc-400 hover:text-zinc-200 hover:bg-surface'
            }`}
          >
            <UploadCloud className="w-4 h-4" />
            <span>Upload Custom Scenes & Folders</span>
          </button>
        </div>

        {/* Tab 1: Historical Dataset Explorer */}
        {activeTab === 'historical' && (
          <HistoricalDatasetSelector />
        )}

        {/* Tab 2: Custom File / Folder Ingestion */}
        {activeTab === 'upload' && (
          <div className="space-y-6">
            {/* Feature Highlights Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-3 bg-surface border border-line rounded-md">
                <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
                  <Sparkles className="w-4 h-4 text-amber-400" />
                  <span>Cloud-Gap Imputation</span>
                </div>
                <p className="text-[11px] text-zinc-400 mt-1">
                  Fills cloudy cells with kriging: a weighted average of nearby cells on the same day and up to four days before and after.
                </p>
              </div>

              <div className="p-3 bg-surface border border-line rounded-md">
                <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
                  <Zap className="w-4 h-4 text-blue-400" />
                  <span>Spatial Downscaling (~250 m)</span>
                </div>
                <p className="text-[11px] text-zinc-400 mt-1">
                  Turns ~3.9 km cells into a ~250 m grid by kriging, with a small share of detail from XGBoost, Random Forest and LightGBM. Works for the NO₂ days of the bundled Mumbai dataset.
                </p>
              </div>

              <div className="p-3 bg-surface border border-line rounded-md">
                <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
                  <FolderArchive className="w-4 h-4 text-teal-400" />
                  <span>Batch & Folder Support</span>
                </div>
                <p className="text-[11px] text-zinc-400 mt-1">
                  Select a whole folder of daily rasters; they are processed one after another.
                </p>
              </div>
            </div>

            {/* File / Folder Dropzone */}
            <FileUploader
              onFilesSelected={handleFilesSelected}
              disabled={isProcessing}
              folderName={folderName}
            />

            {/* Upload & Processing Queue */}
            <UploadQueue
              files={files}
              onRemoveFile={handleRemoveFile}
              onProcessAll={handleProcessAll}
              onClearCompleted={handleClearCompleted}
              isProcessing={isProcessing}
            />
          </div>
        )}
      </main>
    </div>
  );
}

