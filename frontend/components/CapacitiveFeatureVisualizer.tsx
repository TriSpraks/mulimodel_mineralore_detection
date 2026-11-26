"use client";

import React from "react";

interface CapacitiveFeatureVisualizerProps {
  data?: Record<string, unknown>;
  importances?: Record<string, number>;
}

const FEATURE_LABELS: Record<string, { name: string; unit: string; desc: string }> = {
  c_max: { name: "Peak Capacitance", unit: "pF", desc: "Maximum dielectric charge accumulation" },
  f_min: { name: "Base Resonance", unit: "MHz", desc: "Tank circuit fundamental frequency" },
  c_avg: { name: "Mean Capacitance", unit: "pF", desc: "Static relative permittivity baseline" },
  c_min: { name: "Min Capacitance", unit: "pF", desc: "Lower dielectric boundary" },
  f_max: { name: "Peak Resonance", unit: "MHz", desc: "High-frequency dielectric limit" },
  c_span: { name: "Dynamic Span", unit: "pF", desc: "Permittivity response amplitude (max - min)" },
  c_std: { name: "Dispersion / Std", unit: "pF", desc: "Structural dielectric variance & noise" },
};

export function CapacitiveFeatureVisualizer({
  data,
  importances,
}: CapacitiveFeatureVisualizerProps) {
  // Extract values if available
  const rawFeatures: Record<string, number> = {};

  if (data) {
    const cand = (data.reading || data.data || data) as Record<string, unknown>;
    const featureKeys = ["c_min", "c_max", "c_avg", "c_span", "c_std", "f_min", "f_max"];
    const featureObj =
      cand.features && typeof cand.features === "object" && !Array.isArray(cand.features)
        ? (cand.features as Record<string, unknown>)
        : null;
    const featureList = (
      Array.isArray(cand.features) ? cand.features : cand.feature_vector
    ) as number[] | undefined;

    if (featureObj) {
      featureKeys.forEach((k) => {
        if (typeof featureObj[k] === "number") {
          rawFeatures[k] = featureObj[k] as number;
        }
      });
    } else if (Array.isArray(featureList) && featureList.length === 7) {
      featureKeys.forEach((k, idx) => {
        rawFeatures[k] = featureList[idx];
      });
    } else {
      featureKeys.forEach((k) => {
        if (typeof cand[k] === "number") {
          rawFeatures[k] = cand[k] as number;
        }
      });
    }
  }

  // Feature weights / importances for the Random Forest classifier
  const defaultImportances: Record<string, number> = {
    c_max: 0.18,
    f_min: 0.166,
    c_avg: 0.153,
    c_min: 0.142,
    f_max: 0.139,
    c_span: 0.119,
    c_std: 0.101,
  };

  const weights = importances && Object.keys(importances).length > 1
    ? importances
    : defaultImportances;

  const sortedFeatures = Object.entries(weights).sort((a, b) => b[1] - a[1]);

  return (
    <div className="space-y-3.5">
      <div className="rounded-md border border-line/50 bg-base-900/40 p-2.5 text-[11px] text-ink-400 leading-snug">
        Random Forest classifier evaluates the 7D electrical permittivity & LC resonance feature vector extracted by the FDC2214 sensor.
      </div>

      <div className="space-y-2.5">
        {sortedFeatures.map(([featKey, weight], i) => {
          const meta = FEATURE_LABELS[featKey] || { name: featKey, unit: "", desc: "" };
          const val = rawFeatures[featKey];
          const pct = Math.round(weight * 100);

          return (
            <div key={featKey} className="group">
              <div className="mb-1 flex items-baseline justify-between text-xs">
                <div className="flex items-center gap-1.5">
                  <span className="font-medium text-ink-200">{meta.name}</span>
                  <span className="font-mono text-[10px] text-ink-500 uppercase">({featKey})</span>
                </div>
                <div className="flex items-center gap-2">
                  {val !== undefined && (
                    <span className="font-mono text-[11px] text-green-400 font-medium">
                      {val.toFixed(2)} {meta.unit}
                    </span>
                  )}
                  <span className="font-mono text-[10px] text-ink-500">
                    {pct}% weight
                  </span>
                </div>
              </div>

              <div className="h-1.5 w-full overflow-hidden rounded-full bg-base-800">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${
                    i === 0 ? "bg-green-400" : i < 3 ? "bg-green-500/70" : "bg-base-600"
                  }`}
                  style={{ width: `${Math.max(4, pct * 2.5)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
