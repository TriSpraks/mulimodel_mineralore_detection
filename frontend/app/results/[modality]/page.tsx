"use client";

import { useEffect, useState, useRef, useCallback } from "react";
import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import { Sidebar } from "@/components/Sidebar";
import { Icon } from "@/components/Icon";
import { MetricCard } from "@/components/MetricCard";
import { ProbabilityBars } from "@/components/ProbabilityBars";
import { EnsembleBreakdown } from "@/components/EnsembleBreakdown";
import { CapacitiveFeatureVisualizer } from "@/components/CapacitiveFeatureVisualizer";
import { getModality, ModalityKey } from "@/lib/modalities";
import { runModality, runComposite, ModalityResult, CompositeResult, normalizeBackendPayload } from "@/lib/api";
import { FuzzyDiagnosticsCard } from "@/components/FuzzyDiagnosticsCard";

type ErrorKind = "no-endpoint" | "fetch-error";

/** JSON stringify that truncates long arrays so huge sensor dumps don't blow up the DOM. */
function prettySensorJson(value: unknown): string {
  return JSON.stringify(
    value,
    (_key, v) =>
      Array.isArray(v) && v.length > 24
        ? [...v.slice(0, 6), `… (${v.length} items)`]
        : v,
    2
  );
}

interface AppError {
  kind: ErrorKind;
  message: string;
}

function getInitialStatus(key: string): string {
  if (key === "capacitive") return "Reading capacitance sensor...";
  if (key === "classification") return "Capturing multimodal sensor data...";
  return "Capturing image from Edge Device...";
}

function formatEta(seconds: number): string {
  if (seconds <= 0) return "few seconds";
  if (seconds < 60) return `~${seconds}s`;
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  if (secs === 0) return `~${mins}m`;
  return `~${mins}m ${secs}s`;
}

interface ModalityHeaderInfo {
  badge1: string;
  badge2: string;
  title: string;
  description: string;
}

function getModalityHeaderInfo(key: string, sourceMode: "pi" | "upload"): ModalityHeaderInfo {
  if (key === "rgb") {
    if (sourceMode === "upload") {
      return {
        badge1: "RGB VISION",
        badge2: "CUSTOM PHOTO ANALYSIS",
        title: "RGB Vision Mineral Classification",
        description: "Upload high-resolution mineral specimen photographs to classify mineral composition using the full ensemble vision model.",
      };
    }
    return {
      badge1: "RGB VISION",
      badge2: "EDGE OPTICAL ANALYSIS",
      title: "RGB Vision Mineral Classification",
      description: "Classify mineral ore samples using optical imagery captured directly from the Raspberry Pi camera processed through the deep learning ensemble.",
    };
  }

  if (key === "microscopic") {
    return {
      badge1: "MICROSCOPIC VISION",
      badge2: "GRAIN & CRYSTAL TEXTURE ANALYSIS",
      title: "Microscopic Mineral Ore Classification",
      description: "Analyze microscopic grain morphology, crystal texture, and mineral boundaries using the deep learning ensemble. Drop or select any microscopic imagery below to run instantaneous inference.",
    };
  }

  if (key === "capacitive") {
    return {
      badge1: "CAPACITIVE SENSING",
      badge2: "DIELECTRIC RESONANCE ANALYSIS",
      title: "Capacitive Mineral Ore Classification",
      description: "Measure electrical permittivity and dielectric properties across multi-frequency sweeps using edge sensor arrays connected to a trained Random Forest classifier.",
    };
  }

  if (key === "classification") {
    return {
      badge1: "FUSED MULTIMODAL",
      badge2: "CONSENSUS ENSEMBLE",
      title: "Multimodal Consensus Mineral Classification",
      description: "Simultaneous inference fusing RGB visual imagery with capacitive dielectric sensing from the edge device to generate a high-confidence consensus mineral classification report.",
    };
  }

  return {
    badge1: (key || "MODALITY").toUpperCase(),
    badge2: "EDGE SENSING",
    title: `${(key || "").toUpperCase()} Mineral Ore Detection`,
    description: `Sensor analysis and mineral ore classification for ${key}.`,
  };
}

export default function ResultsPage() {
  const params = useParams<{ modality: string }>();
  const searchParams = useSearchParams();
  const modeParam = searchParams.get("mode");
  const key = params.modality as ModalityKey | "classification";
  const config = getModality(key);

  // Modality modes:
  // - microscopic: upload only (no edge sensor)
  // - capacitive / classification: Pi edge data only
  // - rgb: both Pi camera and drag & drop image upload
  const canUpload = key === "rgb" || key === "microscopic";
  const canPi = key === "rgb" || key === "capacitive" || key === "classification";

  const initialMode: "pi" | "upload" =
    key === "microscopic" || modeParam === "upload" ? "upload" : "pi";

  const [sourceMode, setSourceMode] = useState<"pi" | "upload">(initialMode);
  const headerInfo = getModalityHeaderInfo(key, sourceMode);
  const [loading, setLoading] = useState(
    key !== "microscopic" && modeParam !== "upload"
  );
  const [single, setSingle] = useState<ModalityResult | null>(null);
  const [composite, setComposite] = useState<CompositeResult | null>(null);
  const [error, setError] = useState<AppError | null>(null);

  const [streamState, setStreamState] = useState<{status: string, model?: string, progress?: number, image?: string, data?: Record<string, unknown>} | null>(null);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [etaFloor, setEtaFloor] = useState<number | null>(null);
  const [mediaSlide, setMediaSlide] = useState<0 | 1>(0);
  const touchStartX = useRef<number | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  // File upload state
  const [uploadedBase64, setUploadedBase64] = useState<string | null>(null);
  const [uploadedPreview, setUploadedPreview] = useState<string | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFile = useCallback((file: File) => {
    if (!file.type.startsWith("image/")) {
      setError({ kind: "fetch-error", message: "Please provide a valid image file (PNG, JPG, WEBP)." });
      return;
    }
    setError(null);
    setUploadedFileName(file.name);
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result as string;
      const base64 = result.replace(/^data:image\/[a-z0-9+.-]+;base64,/, "");
      setUploadedBase64(base64);
      setUploadedPreview(result);
    };
    reader.readAsDataURL(file);
  }, []);

  const startScan = useCallback((skipTrigger = false, readingId?: number) => {
    setLoading(true);
    setSingle(null);
    setComposite(null);
    setError(null);
    setStreamState({ status: getInitialStatus(key) });
    setCountdown(null);
    setEtaFloor(null);

    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    const baseUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";
    const queryParts: string[] = [];
    if (skipTrigger) queryParts.push("skip_trigger=true");
    if (readingId !== undefined) queryParts.push(`reading_id=${readingId}`);
    const qs = queryParts.length > 0 ? `?${queryParts.join("&")}` : "";
    const url = `${baseUrl}/api/classify/stream/${key}${qs}`;
    const es = new EventSource(url);
    eventSourceRef.current = es;

    es.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.error) {
          setError({ kind: "fetch-error", message: data.error });
          setLoading(false);
          es.close();
          return;
        }
        if (data.status === "capturing") {
          setStreamState(prev => ({
            ...prev,
            status: key === "capacitive"
              ? "Reading capacitance sensor..."
              : key === "classification"
              ? "Capturing multimodal sensor data..."
              : skipTrigger
              ? "Processing uploaded image..."
              : "Capturing image from Edge Device..."
          }));
        } else if (data.status === "features_ready") {
          setStreamState(prev => ({
            ...prev,
            status: "Capacitance read complete! Running inference...",
            data: (data.reading as Record<string, unknown>) ?? (data.data as Record<string, unknown>) ?? { features: data.features }
          }));
        } else if (data.status === "image_ready") {
          setStreamState(prev => ({
            ...prev,
            status: "Image ready! Running models...",
            image: data.image_base64
          }));
        } else if (data.status === "inferring") {
          if (data.eta_seconds !== undefined) {
             setCountdown(Math.ceil(data.eta_seconds));
          }
          if (data.eta_floor !== undefined) {
             setEtaFloor(Math.ceil(data.eta_floor));
          }
          
          setStreamState(prev => ({
            ...prev,
            status: `Analyzing with ${data.model}...`,
            progress: data.progress,
            image: prev?.image || undefined,
            data: prev?.data
          }));
        } else if (data.status === "done") {
          setCountdown(null);
          setEtaFloor(null);
          setTimeout(() => {
            const r = data.result;
            if (data.is_composite || r.winner) {
              const fcRaw = r.fuzzy_consensus;
              setComposite({
                winner: r.winner,
                results: (r.results || []).map((item: any) =>
                  normalizeBackendPayload(item.modality, item)
                ),
                fuzzyConsensus: fcRaw
                  ? {
                      winnerModality: fcRaw.winner_modality || r.winner,
                      winnerClass: fcRaw.winner_class || "",
                      consensusTier: fcRaw.consensus_tier || "",
                      consensusScore: Number(fcRaw.consensus_score || 0),
                      statusColor: fcRaw.status_color || "#22c55e",
                      isUnanimous: Boolean(fcRaw.is_unanimous),
                      agreementRatio: fcRaw.agreement_ratio || "",
                      notes: fcRaw.notes || "",
                      rankedModalities: fcRaw.ranked_modalities,
                    }
                  : undefined,
              });
            } else {
              setSingle(normalizeBackendPayload(r.modality, r));
            }
            setLoading(false);
          }, 100);
          es.close();
        }
      } catch (err) {
        console.error("SSE parse error", err);
      }
    };

    es.onerror = () => {
      setError({
        kind: "fetch-error",
        message: "Failed to connect to backend endpoint or connection was lost."
      });
      setLoading(false);
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
        eventSourceRef.current = null;
      }
    };
  }, [key]);

  const startUploadScan = useCallback(async () => {
    if (!uploadedBase64) return;
    setLoading(true);
    setSingle(null);
    setComposite(null);
    setError(null);
    setStreamState({
      status: "Ingesting image...",
      image: uploadedBase64,
    });
    setCountdown(null);
    setEtaFloor(null);

    const baseUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

    try {
      const pushRes = await fetch(`${baseUrl}/api/sensors/${key}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: uploadedBase64,
          source: "upload",
          filename: uploadedFileName || "uploaded_mineral.jpg"
        }),
      });

      if (!pushRes.ok) {
        const errText = await pushRes.text().catch(() => "");
        throw new Error(`Failed to upload image: ${errText || pushRes.statusText}`);
      }

      const pushJson = await pushRes.json();
      const newReadingId = pushJson.id;

      // Start streaming inference strictly on this newly uploaded reading
      startScan(true, newReadingId);
    } catch (err) {
      setError({
        kind: "fetch-error",
        message: err instanceof Error ? err.message : String(err)
      });
      setLoading(false);
    }
  }, [key, uploadedBase64, uploadedFileName, startScan]);

  useEffect(() => {
    if (key === "microscopic" || modeParam === "upload") {
      setLoading(false);
      setSourceMode("upload");
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
        eventSourceRef.current = null;
      }
    } else {
      setSourceMode("pi");
      startScan(false);
    }
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, [key, modeParam, startScan]);

  useEffect(() => {
    if (countdown === null || !loading) return;
    const timer = setInterval(() => {
      setCountdown((prev) => {
        if (prev === null) return null;
        if (prev <= 1) return 1;
        return prev - 1;
      });
    }, 1000);
    return () => clearInterval(timer);
  }, [countdown === null, loading]);

  const active =
    single ??
    (composite
      ? composite.results.find((r) => r.modality === composite.winner) ?? null
      : null);

  const compositeRgb = composite?.results.find((r) => r.modality === "rgb") ?? null;
  const compositeCap = composite?.results.find((r) => r.modality === "capacitive") ?? null;
  const displayImageBase64 = composite
    ? compositeRgb?.rawImageBase64 || streamState?.image
    : active?.rawImageBase64;
  const displaySensorData = composite ? compositeCap?.rawSensorData : active?.rawSensorData;
  const hasMediaColumn = Boolean(displayImageBase64 || displaySensorData);

  useEffect(() => {
    setMediaSlide(0);
  }, [composite, single]);

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <div className="flex-1 pl-[72px]">

        <main className="mx-auto max-w-[1680px] px-5 py-6 sm:px-6 lg:px-8">
          <Link
            href="/"
            className="mb-5 inline-flex items-center gap-1.5 text-xs font-medium text-ink-500 hover:text-ink-100 transition-colors"
          >
            <Icon name="back" className="h-3.5 w-3.5" />
            Back to overview
          </Link>

          {/* Informational Modality Header Card - Always visible across all modalities and modes */}
          <div className="card relative overflow-hidden p-6 mb-6 border border-line/60 bg-base-900/80">
            <div className="flex items-center gap-2 mb-2.5">
              <span className="inline-flex items-center rounded-sm bg-base-850 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-ink-300 border border-line/60">
                {headerInfo.badge1}
              </span>
              <span className="inline-flex items-center rounded-sm bg-green-500/10 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-green-400 border border-green-500/20">
                {headerInfo.badge2}
              </span>
            </div>
            <h1 className="text-xl font-semibold text-ink-100">
              {headerInfo.title}
            </h1>
            <p className="mt-2 text-xs text-ink-400 leading-relaxed max-w-3xl">
              {headerInfo.description}
            </p>
          </div>

          {/* Mode Switcher for RGB */}
          {key === "rgb" && (
            <div className="flex flex-wrap items-center justify-between gap-3 mb-6 p-2 rounded-lg bg-base-900/60 border border-line/60">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setSourceMode("pi");
                    startScan(false);
                  }}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-semibold transition-all ${
                    sourceMode === "pi"
                      ? "bg-green-500 text-base-950 shadow-sm"
                      : "text-ink-400 hover:text-ink-100 hover:bg-base-800"
                  }`}
                >
                  <Icon name="camera" className="h-3.5 w-3.5" />
                  Capture from Raspberry Pi
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSourceMode("upload");
                    if (eventSourceRef.current) {
                      eventSourceRef.current.close();
                      eventSourceRef.current = null;
                    }
                    setLoading(false);
                    setSingle(null);
                    setComposite(null);
                    setError(null);
                  }}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-semibold transition-all ${
                    sourceMode === "upload"
                      ? "bg-green-500 text-base-950 shadow-sm"
                      : "text-ink-400 hover:text-ink-100 hover:bg-base-800"
                  }`}
                >
                  <Icon name="cloudUpload" className="h-3.5 w-3.5" />
                  Upload Image
                </button>
              </div>
              <span className="text-[11px] text-ink-500 pr-2 hidden sm:inline">
                {sourceMode === "pi" ? "Real-time Edge Pi camera capture" : "Upload mineral image"}
              </span>
            </div>
          )}

          {/* Upload / Drag & Drop Dropzone (for Microscopic, or RGB when in upload mode) */}
          {sourceMode === "upload" && !loading && !active && (
            <div className="space-y-4 mb-6">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  if (e.dataTransfer.files?.[0]) {
                    handleFile(e.dataTransfer.files[0]);
                  }
                }}
                onClick={() => {
                  fileInputRef.current?.click();
                }}
                className={`card flex flex-col items-center justify-center p-10 sm:p-14 text-center rounded-xl border-2 border-dashed transition-all cursor-pointer ${
                  isDragging
                    ? "border-green-400 bg-green-500/10 scale-[1.01] shadow-glow"
                    : "border-line hover:border-green-400/80 bg-base-900/50 hover:bg-base-900/80"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files?.[0]) {
                      handleFile(e.target.files[0]);
                    }
                  }}
                />

                {uploadedPreview ? (
                  <div className="flex flex-col items-center gap-5 w-full max-w-md" onClick={(e) => e.stopPropagation()}>
                    <div className="relative group rounded-lg overflow-hidden border border-line/60 bg-base-950 shadow-xl max-h-72">
                      <img
                        src={uploadedPreview}
                        alt="Uploaded preview"
                        className="max-h-72 w-auto object-contain mx-auto"
                      />
                      <div className="absolute top-2 right-2 bg-black/75 backdrop-blur-md px-2.5 py-1 rounded text-[11px] font-mono text-ink-300 border border-white/10">
                        {uploadedFileName}
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={startUploadScan}
                        className="rounded-md bg-green-500 px-6 py-2.5 text-xs font-semibold text-base-950 transition-colors hover:bg-green-400 shadow-sm"
                      >
                        Run Classification on Image
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setUploadedBase64(null);
                          setUploadedPreview(null);
                          setUploadedFileName(null);
                        }}
                        className="rounded-md border border-line/60 px-4 py-2.5 text-xs font-medium text-ink-300 hover:text-ink-100 hover:bg-base-800 transition-colors"
                      >
                        Choose Different File
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col items-center gap-4">
                    <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-base-800/80 border border-line text-green-400 shadow-inner group-hover:scale-105 transition-transform">
                      <Icon name="cloudUpload" className="h-8 w-8" />
                    </div>
                    <div>
                      <p className="text-base font-semibold text-ink-100">
                        Drop an image file here, or <span className="text-green-400 underline decoration-green-400/50 underline-offset-4">click to browse folders</span>
                      </p>
                      <p className="text-xs text-ink-500 mt-2">
                        Clicking anywhere in this box will open your file manager · Supports PNG, JPG, JPEG, WEBP
                      </p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Loading / Streaming State */}
          {loading && (
            <div className="card flex flex-col md:flex-row items-center p-8 gap-10 min-h-[300px]">
              {streamState?.data && !streamState?.image && (
                <div className="relative shrink-0 w-full md:w-[55%]">
                    <pre
                      className="w-full max-h-[400px] overflow-auto rounded-lg border border-line/40 bg-base-900/60 p-4 font-mono text-[11px] leading-relaxed text-ink-100 shadow-lg animate-fade-in"
                    >{prettySensorJson(streamState.data)}</pre>
                    <div className="absolute top-3 right-3 flex items-center gap-1.5 bg-black/60 backdrop-blur-md text-white text-[10px] px-2.5 py-1 rounded-full border border-white/10 uppercase tracking-wider font-semibold">
                        <span className="pulse-ring h-1.5 w-1.5 rounded-full bg-green-400" /> Live
                    </div>
                </div>
              )}
              {streamState?.image && (
                <div className="relative shrink-0 w-full md:w-[55%]">
                    <img
                      src={`data:image/jpeg;base64,${streamState.image}`}
                      alt="Captured live"
                      className="w-full h-auto max-h-[400px] rounded-lg border border-line/40 object-contain shadow-lg animate-fade-in"
                    />
                    <div className="absolute top-3 right-3 flex items-center gap-1.5 bg-black/60 backdrop-blur-md text-white text-[10px] px-2.5 py-1 rounded-full border border-white/10 uppercase tracking-wider font-semibold">
                        <span className="pulse-ring h-1.5 w-1.5 rounded-full bg-green-400" /> {sourceMode === "upload" ? "Uploaded Image" : "Live"}
                    </div>
                </div>
              )}
              
              <div className="flex flex-col items-start gap-4 flex-1 w-full md:w-[45%] pl-0 md:pl-4">
                <div className="flex items-center gap-3 text-sm text-ink-100 font-medium">
                    <span className="pulse-ring h-2.5 w-2.5 rounded-full bg-green-400" />
                    {streamState?.status || getInitialStatus(key)}
                </div>
                
                {streamState?.progress !== undefined && (
                  <div className="w-full">
                    <div className="w-full max-w-[280px] h-1.5 bg-base-800 rounded-full overflow-hidden">
                        <div 
                            className="h-full bg-green-400 transition-all duration-300 ease-out"
                            style={{ width: `${streamState.progress}%` }}
                        />
                    </div>
                    {countdown !== null ? (
                      <div className="text-[10px] text-ink-400 mt-2 uppercase tracking-wider">
                        Estimated time remaining: {formatEta(countdown)}
                      </div>
                    ) : streamState.progress !== undefined && streamState.progress < 100 ? (
                      <div className="text-[10px] text-ink-400 mt-2 uppercase tracking-wider">
                        Calculating ETA...
                      </div>
                    ) : null}
                  </div>
                )}

                <button 
                  onClick={() => {
                    if (sourceMode === "upload") {
                      startUploadScan();
                    } else {
                      startScan(false);
                    }
                  }}
                  className="mt-2 px-4 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-semibold transition-colors"
                >
                  Cancel / Restart Scan
                </button>
              </div>
            </div>
          )}

          {/* Error state — only shown if an actual error occurs */}
          {!loading && !active && error && (
            <div className="card flex min-h-[220px] flex-col items-center justify-center gap-3 text-center p-8">
              <Icon name="target" className="h-8 w-8 text-red-400" />
              {error.kind === "no-endpoint" ? (
                <>
                  <p className="text-sm font-semibold text-ink-200">
                    Waiting for sensor data
                  </p>
                  <p className="max-w-md text-xs text-ink-500 leading-relaxed">
                    No stored data was found for this modality and the edge
                    device could not provide a fresh reading. Check the Raspberry
                    Pi server (<code className="rounded bg-base-850 border border-line/60 px-1 py-0.5 font-mono text-[11px] text-ink-300">PI_NGROK_URL</code>), or push fresh data to{" "}
                    <code className="rounded bg-base-850 border border-line/60 px-1 py-0.5 font-mono text-[11px] text-ink-300">
                      /api/sensors/{key === "classification" ? "rgb (or capacitive)" : key}
                    </code>
                    .
                  </p>
                </>
              ) : (
                <>
                  <p className="text-sm font-semibold text-red-400">
                    Endpoint Connection Error
                  </p>
                  <p className="max-w-md text-xs text-ink-400 leading-relaxed">{error.message}</p>
                </>
              )}
              <button
                onClick={() => {
                  if (sourceMode === "upload") {
                    startUploadScan();
                  } else {
                    startScan(false);
                  }
                }}
                className="mt-2 px-4 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-semibold text-ink-200 transition-colors"
              >
                Retry
              </button>
            </div>
          )}

          {/* Results Action Bar */}
          {!loading && active && (
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4 p-3 rounded-lg bg-base-900/40 border border-line/50">
              <span className="text-xs font-medium text-ink-300">
                Inference Result
              </span>
              <div className="flex items-center gap-2">
                {key === "rgb" && (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        setSourceMode("pi");
                        startScan(false);
                      }}
                      className="px-3 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-medium text-ink-200 transition-colors"
                    >
                      New Pi Capture
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSourceMode("upload");
                        setSingle(null);
                        setComposite(null);
                        setUploadedPreview(null);
                        setUploadedBase64(null);
                        setUploadedFileName(null);
                      }}
                      className="px-3 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-medium text-ink-200 transition-colors"
                    >
                      Test Another Image
                    </button>
                  </>
                )}
                {key === "microscopic" && (
                  <button
                    type="button"
                    onClick={() => {
                      setSingle(null);
                      setComposite(null);
                      setUploadedPreview(null);
                      setUploadedBase64(null);
                      setUploadedFileName(null);
                    }}
                    className="px-3.5 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-medium text-ink-200 transition-colors"
                  >
                    Upload Another Microscopic Image
                  </button>
                )}
                {key === "capacitive" && (
                  <button
                    type="button"
                    onClick={() => startScan(false)}
                    className="px-3.5 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-medium text-ink-200 transition-colors"
                  >
                    Re-run Capacitive Sweep
                  </button>
                )}
                {key === "classification" && (
                  <button
                    type="button"
                    onClick={() => startScan(false)}
                    className="px-3.5 py-1.5 rounded-md border border-line/60 bg-base-850 hover:bg-line/20 text-xs font-medium text-ink-200 transition-colors"
                  >
                    Re-run Full Multimodal Classification
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Results */}
          {!loading && active && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-start">
              {/* Column 1: analyzed graphs */}
              <div className="space-y-4 lg:col-span-3">
                <section className="card p-4">
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-ink-500">
                    Class probabilities
                  </h3>
                  <ProbabilityBars data={active.probabilities} />
                </section>
                <section className="card p-4">
                  <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-ink-500">
                    {active.modality === "capacitive"
                      ? "Dielectric Feature Signature"
                      : "Ensemble Breakdown"}
                  </h3>
                  {active.modality === "capacitive" ? (
                    <CapacitiveFeatureVisualizer
                      data={active.rawSensorData}
                      importances={active.ensembleBreakdown}
                    />
                  ) : (
                    <EnsembleBreakdown data={active.ensembleBreakdown} />
                  )}
                </section>
                {composite && (
                  <section className="card p-4">
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-ink-500">
                      Modality comparison
                    </h3>
                    <div className="space-y-2.5">
                      {composite.results
                        .slice()
                        .sort((a, b) => b.confidence - a.confidence)
                        .map((r) => (
                          <div
                            key={r.modality}
                            className="flex items-center justify-between text-xs"
                          >
                            <span
                              className={`capitalize ${
                                r.modality === composite.winner
                                  ? "font-medium text-green-400"
                                  : "text-ink-300"
                              }`}
                            >
                              {r.modality}
                              {r.modality === composite.winner && " · best"}
                            </span>
                            <span className="font-mono text-ink-500 text-[11px]">
                              {(r.confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                        ))}
                    </div>
                  </section>
                )}
              </div>

              {/* Column 2: metric values & diagnostics */}
              <div className={`space-y-4 ${hasMediaColumn ? "lg:col-span-5" : "lg:col-span-9"}`}>
                <section className="card p-5">
                  <div className="flex items-start justify-between">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-wider text-ink-500">
                        Predicted mineral
                      </p>
                      <h2 className="mt-1 text-2xl font-semibold text-green-400 font-mono">
                        {active.predictedClass}
                      </h2>
                    </div>
                    {active.fuzzyAnalysis && (
                      <span className={`px-2.5 py-1 rounded-full border text-[11px] font-semibold tracking-wide uppercase ${
                        active.fuzzyAnalysis.fuzzyReliabilityScore >= 80
                          ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                          : active.fuzzyAnalysis.fuzzyReliabilityScore >= 60
                          ? "bg-blue-500/10 text-blue-400 border-blue-500/30"
                          : "bg-amber-500/10 text-amber-400 border-amber-500/30"
                      }`}>
                        {active.fuzzyAnalysis.fuzzyTier}
                      </span>
                    )}
                  </div>
                  <p className="mt-1.5 text-xs text-ink-500">
                    Confidence{" "}
                    <span className="font-mono text-ink-100">
                      {(active.confidence * 100).toFixed(1)}%
                    </span>{" "}
                    · Latency{" "}
                    <span className="font-mono text-ink-100">{(active.latencyMs / 1000).toFixed(1)}s</span>
                    {composite && (
                      <>
                        {" "}
                        · Winning modality{" "}
                        <span className="font-mono capitalize text-green-400">
                          {composite.winner}
                        </span>
                      </>
                    )}
                  </p>
                </section>

                {/* Fuzzy Logic Decision Diagnostics Panel */}
                <FuzzyDiagnosticsCard
                  analysis={active.fuzzyAnalysis}
                  consensus={composite?.fuzzyConsensus}
                />

                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <MetricCard
                    label="Top Confidence"
                    value={(active.confidence * 100).toFixed(1)}
                    suffix="%"
                    accent
                  />
                  {active.modality === "capacitive" ? (
                    <>
                      <MetricCard label="Sensor IC" value="FDC2214" suffix=" LC" />
                      <MetricCard label="Feature Space" value="7D" suffix=" sweep" />
                    </>
                  ) : (
                    <>
                      <MetricCard
                        label="Ensemble Size"
                        value={Object.keys(active.ensembleBreakdown).length.toString()}
                        suffix=" models"
                      />
                      <MetricCard label="Resolution" value="384x384" suffix="px" />
                    </>
                  )}
                  <MetricCard
                    label="Latency"
                    value={(active.latencyMs / 1000).toFixed(2)}
                    suffix="s"
                  />
                </div>

                {composite && (
                  <section className="card p-4">
                    <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-ink-500">
                      Per-modality breakdown
                    </h3>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-line/60 text-ink-500">
                            <th className="pb-2 font-normal">Modality</th>
                            <th className="pb-2 font-normal">Prediction</th>
                            <th className="pb-2 font-normal">Confidence</th>
                            <th className="pb-2 font-normal">Latency</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-line/40">
                          {composite.results.map((r) => (
                            <tr key={r.modality}>
                              <td className="py-2.5 capitalize text-ink-300">
                                {r.modality}
                              </td>
                              <td className="py-2.5 font-medium text-ink-100">{r.predictedClass}</td>
                              <td className="py-2.5 font-mono text-ink-100">
                                {(r.confidence * 100).toFixed(1)}%
                              </td>
                              <td className="py-2.5 font-mono text-ink-400">
                                {(r.latencyMs / 1000).toFixed(2)}s
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}
              </div>

              {/* Column 3: Image FIRST, then Capacitive Data */}
              {hasMediaColumn && (
                <div className="space-y-4 lg:col-span-4">
                  {displayImageBase64 && (
                    <section className="card p-4">
                      <p className="mb-2.5 text-[10px] font-semibold uppercase tracking-wider text-ink-500">
                        {sourceMode === "upload" || key === "microscopic"
                          ? "Specimen Image"
                          : "Captured Image from Raspberry Pi"}
                      </p>
                      <div className="flex items-center justify-center rounded-md border border-line/40 bg-base-950/50 p-2">
                        <img
                          src={`data:image/jpeg;base64,${displayImageBase64}`}
                          alt="Captured sensor data"
                          className="w-full max-h-64 rounded object-contain"
                        />
                      </div>
                    </section>
                  )}

                  {displaySensorData && (
                    <section className="card p-4 space-y-3">
                      <p className="text-[10px] font-semibold uppercase tracking-wider text-ink-500">
                        Capacitive Sensor Data from Raspberry Pi
                      </p>
                      {composite && (
                        <CapacitiveFeatureVisualizer
                          data={displaySensorData}
                          importances={compositeCap?.ensembleBreakdown}
                        />
                      )}
                      <pre className="rounded-md border border-line/40 bg-base-900/60 p-3 font-mono text-[11px] leading-relaxed text-ink-100 overflow-auto max-h-48">
                        {prettySensorJson(displaySensorData)}
                      </pre>
                    </section>
                  )}
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

/** Map a thrown value to a typed AppError. */
function classifyError(err: unknown): AppError {
  if (err instanceof Error) {
    if (err.name === "NoEndpointError") {
      return { kind: "no-endpoint", message: err.message };
    }
    return { kind: "fetch-error", message: err.message };
  }
  return { kind: "fetch-error", message: String(err) };
}
