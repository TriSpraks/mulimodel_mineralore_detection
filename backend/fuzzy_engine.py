"""
fuzzy_engine.py
================
Comprehensive Fuzzy Logic Decision & Reliability Engine for Multimodal Mineral Ore Classification.

Supports all three modalities:
  1. RGB Vision Specimen Classification
  2. Microscopic Reflected Light Imagery
  3. Capacitive Sensor Array Dielectric Measurement

Also provides Multimodal Consensus Fusion across available modalities.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if a < x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    if b < x < c:
        return (c - x) / (c - b) if c != b else 1.0
    return 0.0


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Trapezoidal membership function."""
    if x <= a or x >= d:
        return 0.0
    if a < x < b:
        return (x - a) / (b - a) if b != a else 1.0
    if b <= x <= c:
        return 1.0
    if c < x < d:
        return (d - x) / (d - c) if d != c else 1.0
    return 0.0


class MultimodalFuzzyDecisionEngine:
    """
    Fuzzy Logic Inference Engine for RGB, Microscopic, and Capacitive Ore Modalities.
    """

    def __init__(self, num_classes: int = 5):
        self.num_classes = num_classes
        self.H_max = np.log2(float(num_classes))  # 2.3219 bits for 5 classes

        # Common geological overlaps
        self.domain_overlaps = {
            frozenset(['bornite', 'chalcopyrite']): (
                "Copper-iron sulphide solid solution / intergrowth detected. "
                "Optical reflectance and color variance is naturally high."
            ),
            frozenset(['magnetite', 'hematite']): (
                "Iron oxide series transition (martitization/specularite). "
                "Capacitive permittivity and magnetic properties are critical discriminators."
            ),
            frozenset(['pyrite', 'chalcopyrite']): (
                "Yellow sulphide pair. Pyrite has cubic habit and high dielectric stability; "
                "chalcopyrite has lower hardness and distinct greenish-yellow streak."
            )
        }

    # ── Fuzzy Membership Functions ──────────────────────────────────────────

    def fuzzify_confidence(self, c: float) -> Dict[str, float]:
        return {
            'Low': trapmf(c, -0.1, 0.0, 0.40, 0.60),
            'Medium': trimf(c, 0.45, 0.65, 0.85),
            'High': trapmf(c, 0.75, 0.88, 1.0, 1.1)
        }

    def fuzzify_margin(self, m: float) -> Dict[str, float]:
        return {
            'Narrow': trapmf(m, -0.1, 0.0, 0.15, 0.35),
            'Moderate': trimf(m, 0.20, 0.45, 0.70),
            'Decisive': trapmf(m, 0.55, 0.75, 1.0, 1.1)
        }

    def fuzzify_entropy(self, h: float) -> Dict[str, float]:
        return {
            'Certain': trapmf(h, -0.1, 0.0, 0.30, 0.70),
            'Moderate': trimf(h, 0.50, 1.00, 1.50),
            'Uncertain': trapmf(h, 1.30, 1.80, self.H_max + 0.1, self.H_max + 0.5)
        }

    def compute_entropy(self, probs: List[float]) -> float:
        """Computes Shannon entropy in bits."""
        p_arr = np.array(probs, dtype=np.float64)
        p_arr = np.clip(p_arr, 1e-12, 1.0)
        p_arr = p_arr / np.sum(p_arr)
        return float(-np.sum(p_arr * np.log2(p_arr)))

    # ── Core Inference Evaluation ───────────────────────────────────────────

    def evaluate_distribution(
        self,
        probs_dict: Dict[str, float],
        modality: str = "rgb",
        extra_sensor_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate probability distribution across classes with fuzzy logic rules.
        """
        if not probs_dict:
            return {
                "fuzzy_reliability_score": 0.0,
                "fuzzy_tier": "Inconclusive",
                "fuzzy_tier_code": "inconclusive",
                "status_color": "#ef4444",
                "fuzzy_action_recommendation": "No class probabilities provided.",
                "top_class": "unknown",
                "top_confidence": 0.0,
                "runner_up_class": "unknown",
                "runner_up_confidence": 0.0,
                "margin_gap": 0.0,
                "entropy_bits": 0.0,
                "fuzzy_memberships": {"confidence": {}, "margin": {}, "entropy": {}},
                "domain_notes": [],
                "modality_specific_feedback": "",
            }

        sorted_probs = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
        top1_cls, top1_prob = sorted_probs[0]
        top2_cls = sorted_probs[1][0] if len(sorted_probs) > 1 else top1_cls
        top2_prob = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0

        margin = float(top1_prob - top2_prob)
        entropy = self.compute_entropy(list(probs_dict.values()))

        # Fuzzify inputs
        mu_c = self.fuzzify_confidence(top1_prob)
        mu_m = self.fuzzify_margin(margin)
        mu_h = self.fuzzify_entropy(entropy)

        # Mamdani rule antecedent firings (T-norm: min)
        rule_firings = {
            'R1_Definite': min(mu_c['High'], mu_m['Decisive'], mu_h['Certain']),
            'R2_HighReliable': min(mu_c['High'], mu_m['Moderate'], mu_h['Certain']),
            'R3_Probable_HighConf': min(mu_c['High'], mu_m['Narrow']),
            'R4_Probable_MedConf': min(mu_c['Medium'], mu_m['Decisive'], mu_h['Certain']),
            'R5_Borderline_Margin': min(mu_m['Narrow'], mu_h['Moderate']),
            'R6_Ambiguous_Med': min(mu_c['Medium'], mu_m['Moderate'], mu_h['Moderate']),
            'R7_Inconclusive_Ent': mu_h['Uncertain'],
            'R8_Inconclusive_LowConf': min(mu_c['Low'], mu_m['Narrow']),
            'R9_Borderline_MedNarrow': min(mu_c['Medium'], mu_m['Narrow'], mu_h['Certain']),
            'R10_LowConf_NonNarrow': min(mu_c['Low'], max(mu_m['Moderate'], mu_m['Decisive'])),
        }

        # Consequent singletons
        singletons = {
            'R1_Definite': 98.0,
            'R2_HighReliable': 88.0,
            'R3_Probable_HighConf': 76.0,
            'R4_Probable_MedConf': 74.0,
            'R5_Borderline_Margin': 52.0,
            'R6_Ambiguous_Med': 50.0,
            'R7_Inconclusive_Ent': 25.0,
            'R8_Inconclusive_LowConf': 15.0,
            'R9_Borderline_MedNarrow': 62.0,
            'R10_LowConf_NonNarrow': 35.0,
        }

        sum_w = sum(rule_firings.values())
        if sum_w > 1e-9:
            fuzzy_score = sum(rule_firings[r] * singletons[r] for r in rule_firings) / sum_w
        else:
            fuzzy_score = float(np.clip(top1_prob * 100.0, 0.0, 100.0))

        # Modality-specific adjustments
        domain_notes = []
        pair = frozenset([top1_cls.lower(), top2_cls.lower()])
        if margin < 0.35 and pair in self.domain_overlaps:
            domain_notes.append(self.domain_overlaps[pair])
            if fuzzy_score >= 45.0:
                fuzzy_score = max(45.0, fuzzy_score - 8.0)
            else:
                fuzzy_score = max(0.0, fuzzy_score - 8.0)

        modality_feedback = ""
        if modality == "capacitive":
            # Check capacitive sensor quality
            if extra_sensor_data:
                c_span = float(extra_sensor_data.get("c_span", 1.0))
                c_std = float(extra_sensor_data.get("c_std", 1.0))
                if c_span < 0.05 or c_std < 0.02:
                    fuzzy_score = min(fuzzy_score, 45.0)
                    modality_feedback = "Weak capacitive variance detected — sensor probe contact may be loose."
                    domain_notes.append("Dielectric sweep shows flattened frequency response.")
                elif c_span > 20.0 or c_std > 8.0:
                    fuzzy_score = min(fuzzy_score, 45.0)
                    modality_feedback = "Excessive capacitive jitter detected — ore may be shifting on the plates."
                    domain_notes.append("High dielectric variance indicates unstable sensor contact.")
                else:
                    modality_feedback = "Dielectric permittivity profile is stable across frequency sweeps."
        elif modality == "microscopic":
            modality_feedback = "Microscopic grain structure and boundary morphology evaluated."
        elif modality == "rgb":
            modality_feedback = "Macroscopic surface color, metallic luster, and crystal habit evaluated."

        # Assign Linguistic Tier
        if fuzzy_score >= 82.0 and margin >= 0.35 and entropy <= 1.00:
            tier = "Definite (High Confidence)"
            action = "Automated Classification Confirmed: Ready for automated sorting."
            tier_code = "definite"
            status_color = "#22c55e" # emerald-500
        elif fuzzy_score >= 65.0 and margin >= 0.15:
            tier = "Probable (Good Confidence)"
            action = "Secondary Check Recommended: Reliable for sorting, secondary sensor corroboration advised."
            tier_code = "probable"
            status_color = "#3b82f6" # blue-500
        elif fuzzy_score >= 45.0:
            tier = "Borderline / Ambiguous"
            action = "Mineral Ambiguity Detected: Geological overlap between top candidates. Manual inspection advised."
            tier_code = "borderline"
            status_color = "#f59e0b" # amber-500
        else:
            tier = "Inconclusive"
            action = "Low Reliability / High Entropy: Reject automated classification. Perform XRD / chemical assay."
            tier_code = "inconclusive"
            status_color = "#ef4444" # red-500

        return {
            "fuzzy_reliability_score": round(float(fuzzy_score), 1),
            "fuzzy_tier": tier,
            "fuzzy_tier_code": tier_code,
            "status_color": status_color,
            "fuzzy_action_recommendation": action,
            "top_class": top1_cls,
            "top_confidence": round(float(top1_prob), 4),
            "runner_up_class": top2_cls,
            "runner_up_confidence": round(float(top2_prob), 4),
            "margin_gap": round(margin, 4),
            "entropy_bits": round(entropy, 4),
            "fuzzy_memberships": {
                "confidence": {k: round(v, 3) for k, v in mu_c.items()},
                "margin": {k: round(v, 3) for k, v in mu_m.items()},
                "entropy": {k: round(v, 3) for k, v in mu_h.items()}
            },
            "domain_notes": domain_notes,
            "modality_specific_feedback": modality_feedback
        }

    # ── Convenience Modality Wrappers ───────────────────────────────────────

    def evaluate_rgb(self, probabilities: List[Any]) -> Dict[str, Any]:
        probs_dict = {
            p["label"] if isinstance(p, dict) else p.label: float(p["probability"] if isinstance(p, dict) else p.probability)
            for p in probabilities
        }
        return self.evaluate_distribution(probs_dict, modality="rgb")

    def evaluate_microscopic(self, probabilities: List[Any]) -> Dict[str, Any]:
        probs_dict = {
            p["label"] if isinstance(p, dict) else p.label: float(p["probability"] if isinstance(p, dict) else p.probability)
            for p in probabilities
        }
        return self.evaluate_distribution(probs_dict, modality="microscopic")

    def evaluate_capacitive(self, probabilities: List[Any], sensor_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        probs_dict = {
            p["label"] if isinstance(p, dict) else p.label: float(p["probability"] if isinstance(p, dict) else p.probability)
            for p in probabilities
        }
        return self.evaluate_distribution(probs_dict, modality="capacitive", extra_sensor_data=sensor_data)

    # ── Multimodal Consensus Fusion ─────────────────────────────────────────

    def fuse_multimodal(self, results: List[Any]) -> Dict[str, Any]:
        """
        Fuses predictions from multiple modalities using fuzzy reliability scores.
        """
        if not results:
            return {
                "winner_modality": "unknown",
                "winner_class": "unknown",
                "consensus_tier": "Inconclusive",
                "consensus_score": 0.0,
                "status_color": "#ef4444",
                "is_unanimous": False,
                "agreement_ratio": "0/0",
                "notes": "No modality results available for fusion.",
                "ranked_modalities": [],
                "fused_probabilities": {},
            }

        # Collect top class, reliability, and per-class probability distribution per modality
        modality_ratings = []
        fused_probs: Dict[str, float] = {}
        total_fuzzy_weight = 0.0

        for r in results:
            # Handle dict or Pydantic object
            mod = r.get("modality", "unknown") if isinstance(r, dict) else getattr(r, "modality", "unknown")
            pred_cls = (r.get("predicted_class", "unknown") if isinstance(r, dict) else getattr(r, "predicted_class", "unknown")).lower()
            conf = float(r.get("confidence", 0.0) if isinstance(r, dict) else getattr(r, "confidence", 0.0))
            f_analysis = r.get("fuzzy_analysis") if isinstance(r, dict) else getattr(r, "fuzzy_analysis", None)
            probs_list = r.get("probabilities") if isinstance(r, dict) else getattr(r, "probabilities", None)

            if not f_analysis:
                f_score = conf * 100.0
                f_tier = "Probable"
            else:
                f_score = float(f_analysis.get("fuzzy_reliability_score", conf * 100.0))
                f_tier = f_analysis.get("fuzzy_tier", "Probable")

            weight = max(f_score, 1.0)
            if probs_list:
                total_fuzzy_weight += weight
                for p in probs_list:
                    lbl = (p["label"] if isinstance(p, dict) else p.label).lower()
                    val = float(p["probability"] if isinstance(p, dict) else p.probability)
                    fused_probs[lbl] = fused_probs.get(lbl, 0.0) + val * weight

            modality_ratings.append({
                "modality": mod,
                "predicted_class": pred_cls,
                "confidence": conf,
                "fuzzy_score": f_score,
                "fuzzy_tier": f_tier,
                "raw_result": r
            })

        if total_fuzzy_weight > 0.0:
            fused_probs = {k: round(v / total_fuzzy_weight, 4) for k, v in fused_probs.items()}

        # Rank modalities by fuzzy reliability score (not naive confidence!)
        modality_ratings.sort(key=lambda x: x["fuzzy_score"], reverse=True)
        winner_entry = modality_ratings[0]
        winner_modality = winner_entry["modality"]
        winner_cls = max(fused_probs, key=fused_probs.get) if fused_probs else winner_entry["predicted_class"]

        # Check cross-modal agreement
        classes_predicted = [m["predicted_class"] for m in modality_ratings]
        is_unanimous = len(set(classes_predicted)) == 1
        agreement_count = classes_predicted.count(winner_cls)
        total_modalities = len(classes_predicted)

        if is_unanimous and total_modalities > 1:
            consensus_tier = "Definite (Multimodal Consensus)"
            consensus_score = min(100.0, winner_entry["fuzzy_score"] + 6.0)
            notes = f"Unanimous cross-modal consensus ({total_modalities} modalities agree on {winner_cls.capitalize()})."
            color = "#22c55e"
        elif agreement_count > total_modalities / 2:
            consensus_tier = "Probable (Majority Consensus)"
            consensus_score = winner_entry["fuzzy_score"]
            notes = f"Majority agreement ({agreement_count}/{total_modalities} modalities agree on {winner_cls.capitalize()})."
            color = "#3b82f6"
        else:
            consensus_tier = "Cross-Modal Ambiguity"
            consensus_score = max(35.0, winner_entry["fuzzy_score"] - 15.0)
            disagree_items = [m["modality"] + "=" + m["predicted_class"] for m in modality_ratings]
            notes = "Modalities disagree: " + ", ".join(disagree_items) + ". Review flagged."
            color = "#f59e0b"

        return {
            "winner_modality": winner_modality,
            "winner_class": winner_cls,
            "consensus_tier": consensus_tier,
            "consensus_score": round(float(consensus_score), 1),
            "status_color": color,
            "is_unanimous": is_unanimous,
            "agreement_ratio": f"{agreement_count}/{total_modalities}",
            "notes": notes,
            "fused_probabilities": fused_probs,
            "ranked_modalities": [
                {
                    "modality": m["modality"],
                    "predicted_class": m["predicted_class"],
                    "fuzzy_score": m["fuzzy_score"],
                    "confidence": m["confidence"],
                }
                for m in modality_ratings
            ]
        }


# Global singleton instance
fuzzy_engine = MultimodalFuzzyDecisionEngine()
