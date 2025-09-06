"""
Pydantic models for structured LLM responses
Ensures consistent, validated outputs from GPT-4o using instructor
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Union
from enum import Enum

class RiskLevel(str, Enum):
    """Risk level enumeration"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class AgeGroup(str, Enum):
    """Age group categories"""
    INFANTS = "0-1"
    CHILDREN = "1-14" 
    YOUNG_ADULTS = "15-24"
    ADULTS = "25-44"
    MIDDLE_AGED = "45-64"
    ELDERLY = "65-84"
    VERY_ELDERLY = "85+"
    ALL_AGES = "all"

class TrendDirection(str, Enum):
    """Trend direction"""
    IMPROVING = "improving"
    STABLE = "stable"
    WORSENING = "worsening"
    MIXED = "mixed"

# ============================================================================
# MORTALITY PATTERN ANALYSIS SCHEMAS
# ============================================================================

class MortalityPattern(BaseModel):
    """Individual mortality pattern identified by LLM"""
    pattern_name: str = Field(description="Concise name for the pattern")
    description: str = Field(description="Detailed description of the pattern")
    affected_ages: List[AgeGroup] = Field(description="Age groups most affected")
    trend_direction: TrendDirection = Field(description="Direction of the trend")
    confidence_level: float = Field(ge=0.0, le=1.0, description="Confidence in this pattern (0-1)")
    actuarial_implications: str = Field(description="Key implications for actuaries")

class RiskFactor(BaseModel):
    """Identified risk factor"""
    name: str = Field(description="Name of the risk factor")
    description: str = Field(description="Description of the risk")
    risk_level: RiskLevel = Field(description="Assessed risk level")
    time_horizon: str = Field(description="When this risk may manifest (e.g., '5-10 years')")
    mitigation_strategies: List[str] = Field(description="Potential mitigation approaches")

class MortalityAnomaly(BaseModel):
    """Anomalous pattern requiring investigation"""
    anomaly_type: str = Field(description="Type of anomaly")
    description: str = Field(description="What makes this anomalous")
    affected_demographics: List[str] = Field(description="Demographics affected")
    potential_causes: List[str] = Field(description="Possible explanations")
    investigation_priority: RiskLevel = Field(description="Priority for investigation")

class MortalityPatternAnalysis(BaseModel):
    """Complete mortality pattern analysis response"""
    analysis_summary: str = Field(description="Executive summary of key findings")
    emerging_patterns: List[MortalityPattern] = Field(description="Identified emerging patterns", max_items=5)
    risk_factors: List[RiskFactor] = Field(description="Key risk factors identified", max_items=5)
    anomalies: List[MortalityAnomaly] = Field(description="Anomalies requiring attention", max_items=3)
    overall_assessment: str = Field(description="Overall assessment and key recommendations")

# ============================================================================
# MORTALITY SCENARIOS
# ============================================================================

class DemographicImpact(BaseModel):
    """Impact on specific demographic cohort"""
    cohort: str = Field(description="Demographic cohort (e.g., 'Males 65+', 'Low-income adults', 'Children 0-5')")
    impact_multiplier: float = Field(ge=0.0, le=5.0, description="Multiplier relative to general population (1.0 = same as general)")
    rationale: str = Field(description="Why this cohort is affected differently")

class SeverityOutcome(BaseModel):
    """Different severity outcome for a scenario"""
    severity: str = Field(description="Severity level: 'optimistic', 'best_estimate', or 'pessimistic'")
    probability: float = Field(ge=0.0, le=1.0, description="Probability of this severity outcome (0-1)")
    impact_magnitude: float = Field(ge=-0.5, le=0.5, description="Impact on general population mortality (-50% to +50%)")
    description: str = Field(description="Description of what this severity level entails")
    demographic_impacts: List[DemographicImpact] = Field(description="Differential impacts on demographic cohorts", max_items=4)

class EnhancedMortalityScenario(BaseModel):
    """Individual mortality scenario with multiple outcomes and demographic impacts"""
    name: str = Field(description="Scenario name")
    description: str = Field(description="Overall scenario description")
    time_horizon: str = Field(description="Expected timeframe (e.g., '10-20 years')")
    geographic_scope: str = Field(description="Geographic scope (e.g., 'Global', 'US only')")
    severity_outcomes: List[SeverityOutcome] = Field(description="Three severity outcomes: optimistic, best estimate, pessimistic", min_items=3, max_items=3)
    early_warning_indicators: List[str] = Field(description="Signs to watch for", max_items=4)
    mitigation_strategies: List[str] = Field(description="Potential responses", max_items=4)

# Keep the original for backward compatibility
class MortalityScenario(BaseModel):
    """Individual mortality scenario (legacy format)"""
    name: str = Field(description="Scenario name")
    description: str = Field(description="Detailed scenario description")
    probability: float = Field(ge=0.0, le=1.0, description="Probability of occurrence (0-1)")
    impact_magnitude: float = Field(ge=-0.5, le=0.5, description="Impact on mortality (-50% to +50%)")
    time_horizon: str = Field(description="Expected timeframe (e.g., '10-20 years')")
    age_groups_affected: List[AgeGroup] = Field(description="Most affected age groups")
    geographic_scope: str = Field(description="Geographic scope (e.g., 'Global', 'US only')")
    early_warning_indicators: List[str] = Field(description="Signs to watch for", max_items=3)
    mitigation_strategies: List[str] = Field(description="Potential responses", max_items=3)

class EnhancedScenarioAnalysis(BaseModel):
    """Enhanced scenario analysis with multiple severity outcomes"""
    analysis_overview: str = Field(description="Overview of scenario landscape")
    scenarios: List[EnhancedMortalityScenario] = Field(description="Enhanced scenarios with multiple outcomes", min_items=3, max_items=6)
    critical_scenarios: List[str] = Field(description="Names of most critical scenarios to monitor")
    demographic_summary: str = Field(description="Summary of key demographic vulnerability patterns")
    strategic_implications: str = Field(description="Key strategic implications for planning")
    monitoring_recommendations: str = Field(description="Recommendations for ongoing monitoring")

# Keep original for backward compatibility
class ScenarioAnalysis(BaseModel):
    """Complete scenario analysis response (legacy format)"""
    analysis_overview: str = Field(description="Overview of scenario landscape")
    scenarios: List[MortalityScenario] = Field(description="Generated scenarios", min_items=3, max_items=7)
    critical_scenarios: List[str] = Field(description="Names of most critical scenarios to monitor")
    strategic_implications: str = Field(description="Key strategic implications for planning")
    monitoring_recommendations: str = Field(description="Recommendations for ongoing monitoring")

# ============================================================================
# PROJECTION ANALYSIS
# ============================================================================

class ModelAssessment(BaseModel):
    """Assessment of model performance"""
    model_name: str = Field(description="Name of the model")
    strengths: List[str] = Field(description="Key strengths of this model")
    limitations: List[str] = Field(description="Known limitations")
    weight_appropriateness: str = Field(description="Assessment of model weight in ensemble")

class ProjectionAnalysis(BaseModel):
    """Analysis of mortality projections"""
    reasonableness_assessment: str = Field(description="Assessment of projection reasonableness")
    key_uncertainties: List[str] = Field(description="Primary sources of uncertainty", max_items=5)
    actuarial_implications: str = Field(description="Implications for actuarial planning")
    model_reliability: str = Field(description="Overall assessment of model reliability")
    life_expectancy_outlook: str = Field(description="Interpretation of life expectancy projections")
    ensemble_assessment: str = Field(description="Assessment of ensemble approach")
    recommendations: List[str] = Field(description="Key recommendations", max_items=4)

# ============================================================================
# UNCERTAINTY ANALYSIS
# ============================================================================

class UncertaintyComponent(BaseModel):
    """Individual uncertainty component analysis"""
    component_name: str = Field(description="Name of uncertainty component")
    relative_importance: float = Field(ge=0.0, le=1.0, description="Relative importance (0-1)")
    interpretation: str = Field(description="What this component represents")
    reduction_strategies: List[str] = Field(description="How to reduce this uncertainty")

class UncertaintyAnalysis(BaseModel):
    """Complete uncertainty analysis"""
    dominant_uncertainty: str = Field(description="Which uncertainty source dominates")
    explanation: str = Field(description="Why this source dominates")
    component_analysis: List[UncertaintyComponent] = Field(description="Analysis of each component")
    risk_management_implications: str = Field(description="Risk management implications")
    decision_making_guidance: str = Field(description="Guidance for decision-making under uncertainty")
    improvement_priorities: List[str] = Field(description="Priorities for reducing uncertainty")

# ============================================================================
# VALIDATION ANALYSIS
# ============================================================================

class ValidationMetric(BaseModel):
    """Individual validation metric assessment"""
    metric_name: str = Field(description="Name of the metric")
    value: Union[float, str] = Field(description="Metric value")
    interpretation: str = Field(description="What this metric means")
    quality_assessment: str = Field(description="Whether this indicates good/poor performance")

class ValidationAnalysis(BaseModel):
    """Complete validation analysis"""
    overall_reliability: str = Field(description="Overall model reliability assessment")
    accuracy_assessment: str = Field(description="Assessment of model accuracy")
    coverage_evaluation: str = Field(description="Evaluation of prediction interval coverage")
    metric_assessments: List[ValidationMetric] = Field(description="Individual metric assessments")
    strengths: List[str] = Field(description="Key model strengths identified")
    concerns: List[str] = Field(description="Areas of concern")
    usage_recommendations: str = Field(description="Recommendations for practical model use")

# ============================================================================
# SURFACE ANALYSIS
# ============================================================================

class AgeSpecificTrend(BaseModel):
    """Trend analysis for specific age group"""
    age_group: str = Field(description="Age group (e.g., '0-1', '15-24', '65+', etc.)")
    trend_description: str = Field(description="Description of mortality trend")
    key_changes: List[str] = Field(description="Key changes observed")
    contributing_factors: List[str] = Field(description="Factors contributing to trends")

class SurfaceAnalysis(BaseModel):
    """Analysis of mortality surface patterns"""
    overall_summary: str = Field(description="High-level summary of mortality surface")
    age_patterns: List[AgeSpecificTrend] = Field(description="Age-specific patterns", max_items=6)
    temporal_trends: str = Field(description="Key temporal trends across all ages")
    notable_features: List[str] = Field(description="Notable features in the surface", max_items=4)
    actuarial_insights: str = Field(description="Key insights for actuarial practice")
    policy_implications: str = Field(description="Implications for policy and planning")

# ============================================================================
# GENERAL COMMENTARY
# ============================================================================

class KeyInsight(BaseModel):
    """Individual key insight"""
    insight: str = Field(description="The insight or finding")
    evidence: str = Field(description="Supporting evidence")
    implications: str = Field(description="Practical implications")

class GeneralCommentary(BaseModel):
    """General commentary on visualizations or data"""
    executive_summary: str = Field(description="Executive summary of findings")
    key_insights: List[KeyInsight] = Field(description="Key insights", max_items=4)
    recommendations: List[str] = Field(description="Actionable recommendations", max_items=4)
    stakeholder_implications: Dict[str, str] = Field(description="Implications for different stakeholders")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_schema_for_analysis_type(analysis_type: str) -> BaseModel:
    """Get the appropriate Pydantic model for a given analysis type"""
    schema_mapping = {
        "mortality_patterns": MortalityPatternAnalysis,
        "scenarios": ScenarioAnalysis,
        "projections": ProjectionAnalysis,
        "uncertainty": UncertaintyAnalysis,
        "validation": ValidationAnalysis,
        "surface": SurfaceAnalysis,
        "commentary": GeneralCommentary
    }
    
    return schema_mapping.get(analysis_type, GeneralCommentary)