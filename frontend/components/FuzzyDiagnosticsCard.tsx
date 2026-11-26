"use client";

import React from "react";
import type { FuzzyAnalysis, FuzzyConsensus } from "@/lib/api";

interface FuzzyDiagnosticsCardProps {
  analysis?: FuzzyAnalysis;
  consensus?: FuzzyConsensus;
  className?: string;
}

export function FuzzyDiagnosticsCard({
  analysis,
  consensus,
  className = "",
}: FuzzyDiagnosticsCardProps) {
  if (!analysis && !consensus) return null;

  // Determine badge styling based on tier
  const tier = consensus?.consensusTier || analysis?.fuzzyTier || "Evaluating...";
  const score = consensus?.consensusScore ?? analysis?.fuzzyReliabilityScore ?? 0;

  const isHigh = score >= 80;
  const isMed = score >= 60 && score < 80;
  const isAmbiguous = score >= 45 && score < 60;

  const badgeBg = isHigh
    ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
    : isMed
    ? "bg-blue-500/10 text-blue-400 border-blue-500/30"
    : isAmbiguous
    ? "bg-amber-500/10 text-amber-400 border-amber-500/30"
    : "bg-rose-500/10 text-rose-400 border-rose-500/30";

  const barColor = isHigh
    ? "bg-emerald-400"
    : isMed
    ? "bg-blue-400"
    : isAmbiguous
    ? "bg-amber-400"
    : "bg-rose-400";

  return (
    <section className={`card p-5 border border-line/60 bg-base-850/80 backdrop-blur-sm rounded-xl space-y-4 shadow-sm ${className}`}>
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line/40 pb-3">
        <div className="flex items-center gap-2">
          <div className="h-2 w-2 rounded-full bg-green-400 animate-pulse" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-300">
            Fuzzy Logic Decision Diagnostics
          </h3>
        </div>
        <span
          className={`px-2.5 py-1 rounded-full border text-[11px] font-semibold tracking-wide uppercase transition-all ${badgeBg}`}
        >
          {tier}
        </span>
      </div>

      {/* Consensus Notification if available */}
      {consensus && (
        <div className="p-3 rounded-lg bg-base-900/60 border border-line/40 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-ink-200">Multimodal Fusion Status</span>
            <span className="text-[11px] font-mono text-ink-400">
              Agreement: {consensus.agreementRatio}
            </span>
          </div>
          <p className="text-xs text-ink-400 leading-relaxed">{consensus.notes}</p>
        </div>
      )}

      {/* Reliability Gauge / Score */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-xs font-medium text-ink-400">
            Fuzzy Reliability Score
          </span>
          <span className="font-mono text-sm font-bold text-ink-100">
            {score.toFixed(1)} <span className="text-[10px] text-ink-500 font-normal">/ 100</span>
          </span>
        </div>
        <div className="h-2 w-full bg-base-800 rounded-full overflow-hidden p-0.5 border border-line/30">
          <div
            className={`h-full rounded-full transition-all duration-700 ease-out ${barColor}`}
            style={{ width: `${Math.min(100, Math.max(5, score))}%` }}
          />
        </div>
      </div>

      {/* Diagnostic Metrics Chips */}
      {analysis && (
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 pt-1">
          <div className="p-2.5 rounded-lg bg-base-900/50 border border-line/30">
            <div className="text-[10px] uppercase tracking-wider text-ink-500">Margin Gap (ΔC)</div>
            <div className="font-mono text-xs font-semibold text-ink-200 mt-0.5">
              +{analysis.marginGap.toFixed(4)}
            </div>
            <div className="text-[9px] text-ink-500 truncate mt-0.5">Top-1 vs Runner-up</div>
          </div>

          <div className="p-2.5 rounded-lg bg-base-900/50 border border-line/30">
            <div className="text-[10px] uppercase tracking-wider text-ink-500">Shannon Entropy</div>
            <div className="font-mono text-xs font-semibold text-ink-200 mt-0.5">
              {analysis.entropyBits.toFixed(3)} <span className="text-[9px] text-ink-500">bits</span>
            </div>
            <div className="text-[9px] text-ink-500 truncate mt-0.5">Max: 2.322 bits</div>
          </div>

          <div className="p-2.5 rounded-lg bg-base-900/50 border border-line/30 col-span-2 sm:col-span-1">
            <div className="text-[10px] uppercase tracking-wider text-ink-500">Runner-Up Mineral</div>
            <div className="font-mono text-xs font-semibold text-ink-200 mt-0.5 capitalize truncate">
              {analysis.runnerUpClass}
            </div>
            <div className="text-[9px] text-ink-500 truncate mt-0.5">
              {(analysis.runnerUpConfidence * 100).toFixed(1)}% prob
            </div>
          </div>
        </div>
      )}

      {/* Action Recommendation */}
      {analysis?.fuzzyActionRecommendation && (
        <div className="p-3 rounded-lg bg-base-900/40 border border-line/30 space-y-1">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-ink-400">
            Industrial Action Guideline
          </span>
          <p className="text-xs text-ink-200 font-medium leading-relaxed">
            {analysis.fuzzyActionRecommendation}
          </p>
        </div>
      )}

      {/* Domain / Geological Notes */}
      {analysis?.domainNotes && analysis.domainNotes.length > 0 && (
        <div className="p-3 rounded-lg bg-amber-500/5 border border-amber-500/20 space-y-1">
          <div className="flex items-center gap-1.5 text-amber-400 text-xs font-medium">
            <span>⚠</span>
            <span>Geological Ambiguity Alert</span>
          </div>
          {analysis.domainNotes.map((note, idx) => (
            <p key={idx} className="text-xs text-amber-200/90 leading-relaxed pl-3.5 border-l border-amber-500/30">
              {note}
            </p>
          ))}
        </div>
      )}

      {/* Modality specific feedback */}
      {analysis?.modalitySpecificFeedback && (
        <div className="text-[11px] text-ink-500 italic pl-1">
          💡 {analysis.modalitySpecificFeedback}
        </div>
      )}
    </section>
  );
}
