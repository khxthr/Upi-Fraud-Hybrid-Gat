"""
Explanation View Component.
Formats narrative summaries, top contributing factors, and heuristic rule triggers.
"""

from typing import Dict, Any, List


class ExplanationViewFormatter:
    """Formats explanation data for web and API consumers."""

    @classmethod
    def format_explanation(cls, result: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts and enhances narrative and factor breakdown from the evaluation result."""
        summary = result.get("summary", "Transaction evaluated by Hybrid GAT model and Multi-Factor Risk Engine.")
        top_factors = result.get("top_factors", [])
        triggered_rules = result.get("triggered_rules", [])

        formatted_factors = []
        for factor in top_factors:
            if isinstance(factor, dict):
                formatted_factors.append({
                    "factor": factor.get("factor", "Risk Factor"),
                    "score": factor.get("score", 0.0),
                    "description": factor.get("description", ""),
                    "impact": "High" if factor.get("score", 0.0) >= 70 else ("Medium" if factor.get("score", 0.0) >= 40 else "Low"),
                })
            elif isinstance(factor, str):
                formatted_factors.append({
                    "factor": factor,
                    "score": 50.0,
                    "description": factor,
                    "impact": "Medium",
                })

        formatted_rules = []
        for rule in triggered_rules:
            if isinstance(rule, dict):
                formatted_rules.append({
                    "rule": rule.get("rule", "Risk Rule"),
                    "description": rule.get("description", ""),
                    "severity": rule.get("severity", "MEDIUM"),
                })
            elif isinstance(rule, str):
                formatted_rules.append({
                    "rule": rule,
                    "description": rule,
                    "severity": "MEDIUM",
                })

        return {
            "summary": summary,
            "top_factors": formatted_factors,
            "triggered_rules": formatted_rules,
            "rule_count": len(formatted_rules),
        }
