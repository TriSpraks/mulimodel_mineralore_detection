import { ModalityKey, modalities } from "./modalities";

export interface ClassProbability {
  label: string;
  probability: number;
}

export interface FuzzyMemberships {
  confidence: Record<string, number>;
  margin: Record<string, number>;
  entropy: Record<string, number>;
}

export interface FuzzyAnalysis {
  fuzzyReliabilityScore: number;
  fuzzyTier: string;
  fuzzyTierCode: string;
  statusColor: string;
  fuzzyActionRecommendation: string;
  topClass: string;
  topConfidence: number;
  runnerUpClass: string;
  runnerUpConfidence: number;
  marginGap: number;
  entropyBits: number;
  fuzzyMemberships?: FuzzyMemberships;
  domainNotes?: string[];
  modalitySpecificFeedback?: string;
}

export interface FuzzyConsensus {
  winnerModality: string;
  winnerClass: string;
  consensusTier: string;
  consensusScore: number;
  statusColor: string;
  isUnanimous: boolean;
  agreementRatio: string;
  notes: string;
  rankedModalities?: Array<{
    modality: string;
    predicted_class: string;
    fuzzy_score: number;
    confidence: number;
  }>;
}

export interface ModalityResult {
  modality: ModalityKey;
  predictedClass: string;
  confidence: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  probabilities: ClassProbability[];
  ensembleBreakdown: Record<string, number>;
  latencyMs: number;
  rawImageBase64?: string;
  /** Raw Pi sensor payload (e.g. 7D features + baseline stats for capacitive). */
  rawSensorData?: Record<string, unknown>;
  fuzzyAnalysis?: FuzzyAnalysis;
}

export interface CompositeResult {
  winner: ModalityKey;
  results: ModalityResult[];
  fuzzyConsensus?: FuzzyConsensus;
}

/** Returns the configured base URL for the FastAPI backend. */
export function getBackendUrl(): string {
  return process.env.NEXT_PUBLIC_BACKEND_URL?.trim().replace(/\/+$/, "") ?? "";
}

/**
 * Throws `NoEndpointError` when the backend is unreachable.
 * Throws a plain `Error` when the backend returns a non-OK response.
 */
export class NoEndpointError extends Error {
  constructor(public readonly modalityKey: ModalityKey | "classification") {
    super(
      `Backend is unreachable or returned an error for modality "${modalityKey}". ` +
        `Ensure NEXT_PUBLIC_BACKEND_URL points to the running FastAPI backend.`
    );
    this.name = "NoEndpointError";
  }
}

export async function runModality(key: ModalityKey): Promise<ModalityResult> {
  const backendUrl = getBackendUrl();
  if (!backendUrl) {
    throw new NoEndpointError(key);
  }
  const url = `${backendUrl}/api/classify/${key}`;

  let res: Response;
  try {
    res = await fetch(url);
  } catch {
    throw new NoEndpointError(key);
  }

  if (!res.ok) {
    const body = await res.text().catch(() => "");
    if (res.status === 404 || res.status === 503) {
      throw new NoEndpointError(key);
    }
    throw new Error(
      `${key} classification returned HTTP ${res.status}: ${body}`
    );
  }

  return normalizeBackendPayload(key, await res.json());
}

export async function runComposite(): Promise<CompositeResult> {
  const backendUrl = getBackendUrl();
  if (!backendUrl) {
    throw new NoEndpointError("classification");
  }
  const url = `${backendUrl}/api/classify/full`;

  let res: Response;
  try {
    res = await fetch(url);
  } catch {
    throw new NoEndpointError("classification");
  }

  if (!res.ok) {
    const body = await res.text().catch(() => "");
    if (res.status === 404 || res.status === 503) {
      throw new NoEndpointError("classification");
    }
    throw new Error(`Full classification returned HTTP ${res.status}: ${body}`);
  }

  const data = await res.json();

  const fcRaw = data.fuzzy_consensus as Record<string, unknown> | undefined;
  const fuzzyConsensus: FuzzyConsensus | undefined = fcRaw
    ? {
        winnerModality: String(fcRaw.winner_modality ?? data.winner ?? ""),
        winnerClass: String(fcRaw.winner_class ?? ""),
        consensusTier: String(fcRaw.consensus_tier ?? ""),
        consensusScore: Number(fcRaw.consensus_score ?? 0),
        statusColor: String(fcRaw.status_color ?? "#22c55e"),
        isUnanimous: Boolean(fcRaw.is_unanimous ?? false),
        agreementRatio: String(fcRaw.agreement_ratio ?? ""),
        notes: String(fcRaw.notes ?? ""),
        rankedModalities: fcRaw.ranked_modalities as any,
      }
    : undefined;

  return {
    winner: data.winner as ModalityKey,
    results: (data.results ?? []).map((r: Record<string, unknown>) =>
      normalizeBackendPayload(r.modality as ModalityKey, r)
    ),
    fuzzyConsensus,
  };
}

/** Normalize the backend's snake_case JSON into the frontend's camelCase shape. */
export function normalizeBackendPayload(
  key: ModalityKey,
  payload: Record<string, unknown>
): ModalityResult {
  const fRaw = payload.fuzzy_analysis as Record<string, unknown> | undefined;
  const fuzzyAnalysis: FuzzyAnalysis | undefined = fRaw
    ? {
        fuzzyReliabilityScore: Number(fRaw.fuzzy_reliability_score ?? 0),
        fuzzyTier: String(fRaw.fuzzy_tier ?? ""),
        fuzzyTierCode: String(fRaw.fuzzy_tier_code ?? ""),
        statusColor: String(fRaw.status_color ?? "#22c55e"),
        fuzzyActionRecommendation: String(fRaw.fuzzy_action_recommendation ?? ""),
        topClass: String(fRaw.top_class ?? ""),
        topConfidence: Number(fRaw.top_confidence ?? 0),
        runnerUpClass: String(fRaw.runner_up_class ?? ""),
        runnerUpConfidence: Number(fRaw.runner_up_confidence ?? 0),
        marginGap: Number(fRaw.margin_gap ?? 0),
        entropyBits: Number(fRaw.entropy_bits ?? 0),
        fuzzyMemberships: fRaw.fuzzy_memberships as any,
        domainNotes: (fRaw.domain_notes as string[]) ?? [],
        modalitySpecificFeedback: (fRaw.modality_specific_feedback as string) ?? "",
      }
    : undefined;

  return {
    modality: key,
    predictedClass:
      (payload.predicted_class as string) ??
      (payload.label as string) ??
      "Unknown",
    confidence: Number(payload.confidence ?? 0),
    accuracy: Number(payload.accuracy ?? 0),
    precision: Number(payload.precision ?? 0),
    recall: Number(payload.recall ?? 0),
    f1: Number(payload.f1 ?? payload.f1_score ?? 0),
    probabilities: (payload.probabilities as ClassProbability[]) ?? [],
    ensembleBreakdown: (payload.ensemble_breakdown as Record<string, number>) ?? {},
    latencyMs: Number(payload.latency_ms ?? 0),
    rawImageBase64: (payload.raw_image_base64 as string) || undefined,
    rawSensorData: (payload.sensor_data as Record<string, unknown>) || undefined,
    fuzzyAnalysis,
  };
}
