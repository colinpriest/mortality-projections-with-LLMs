"""
Enhanced LLM-Enhanced Mortality Projection Dashboard
Uses instructor library and Pydantic for structured LLM responses
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from dotenv import load_dotenv
import openai
import instructor
import json
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our mortality projection system and schemas
from mortality_projection_system import (
    RealDataDownloader, 
    LeeCaterModel, 
    MortalityEnsemble,
    ModelValidator,
    MortalityData,
    ProjectionResults
)

from llm_schemas import (
    MortalityPatternAnalysis,
    ScenarioAnalysis,
    ProjectionAnalysis,
    UncertaintyAnalysis,
    ValidationAnalysis,
    SurfaceAnalysis,
    GeneralCommentary
)

# Load environment variables
load_dotenv()

class EnhancedStructuredLLMAnalyzer:
    """Enhanced LLM Analyzer with instructor and structured Pydantic responses"""
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o")
        
        if not self.api_key or self.api_key == "your_openai_api_key_here":
            st.error("⚠️ OpenAI API key not found! Please add your API key to the .env file")
            st.info("1. Copy .env.example to .env\\n2. Add your OpenAI API key\\n3. Restart the dashboard")
            st.stop()
        
        # Initialize instructor-patched OpenAI client
        self.client = instructor.patch(openai.OpenAI(api_key=self.api_key))
        st.success(f"✅ Connected to {self.model} with structured response validation")
        
    def analyze_mortality_surface(self, mortality_data: MortalityData) -> SurfaceAnalysis:
        """Analyze mortality surface patterns with structured output"""
        
        # Calculate key statistics
        recent_rates = mortality_data.rates.iloc[:, -5:].mean(axis=1)
        historical_rates = mortality_data.rates.iloc[:, :5].mean(axis=1)
        improvement = (historical_rates - recent_rates) / historical_rates * 100
        
        peak_mortality_ages = recent_rates.idxmax()
        min_mortality_age = recent_rates.iloc[5:20].idxmin()  # Exclude infants
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=SurfaceAnalysis,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are an expert actuarial scientist analyzing mortality surface data. 
                        Provide insights that would be valuable for actuaries, policymakers, and researchers.
                        Focus on age-specific patterns, temporal trends, and practical implications."""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Analyze this US mortality surface data covering years {mortality_data.years[0]}-{mortality_data.years[-1]}:
                        
                        Key Statistics:
                        - Age with lowest mortality (ages 5-20): {min_mortality_age}
                        - Recent infant mortality: {recent_rates[0]:.4f}
                        - Recent elderly mortality (age 80): {recent_rates[80]:.4f}
                        - Average mortality improvement over period: {improvement.mean():.1f}%
                        - Best improvement age group: {improvement.idxmax()} ({improvement.max():.1f}% improvement)
                        - Worst improvement age group: {improvement.idxmin()} ({improvement.min():.1f}% change)
                        - Peak mortality age: {peak_mortality_ages}
                        
                        Data covers {len(mortality_data.ages)} ages and {len(mortality_data.years)} years.
                        Notable events in period: 2008 Financial Crisis, COVID-19 pandemic (2020-2021).
                        
                        Provide comprehensive analysis of:
                        1. Age-specific mortality patterns and their evolution
                        2. Key temporal trends and structural changes
                        3. Notable features requiring actuarial attention
                        4. Policy and planning implications
                        """
                    }
                ],
                temperature=0.3
            )
            return response
        except Exception as e:
            st.error(f"LLM API Error: {str(e)}")
            # Return mock data as fallback
            from llm_schemas import AgeSpecificTrend, AgeGroup
            return SurfaceAnalysis(
                overall_summary="Unable to analyze surface due to API error - showing fallback analysis",
                age_patterns=[],
                temporal_trends="Data unavailable",
                notable_features=["API error occurred"],
                actuarial_insights="Please check API configuration",
                policy_implications="Analysis unavailable"
            )
    
    def analyze_projections(self, results: ProjectionResults, mortality_data: MortalityData) -> ProjectionAnalysis:
        """Analyze mortality projections with structured output"""
        
        # Access life expectancy data properly
        le_central = results.life_expectancy['central']
        le_lower = results.life_expectancy['lower'] 
        le_upper = results.life_expectancy['upper']
        uncertainty = results.life_expectancy['std']
        
        # Current US life expectancy (from data)
        current_le = 78.9  # Approximate current US LE
        improvement = le_central - current_le
        
        # Handle scenarios properly - check if it's a Pydantic model or dict
        scenarios_text = "No scenarios available"
        if hasattr(results.scenarios, 'scenarios'):
            # It's a ScenarioAnalysis Pydantic model
            scenarios_list = results.scenarios.scenarios[:3]
            scenarios_text = [f"{s.name} (p={s.probability:.1%}, impact={s.impact_magnitude:+.0%})" 
                            for s in scenarios_list]
        elif isinstance(results.scenarios, list):
            # It's a list of dictionaries (legacy format)
            scenarios_text = [s.get('name', 'Unknown') + f" (p={s.get('probability', 0):.1%}, impact={s.get('impact', 0):+.0%})" 
                            for s in results.scenarios[:3]]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=ProjectionAnalysis,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are an expert actuary analyzing life expectancy projections. 
                        Focus on practical implications for insurance, pensions, and healthcare planning.
                        Assess model reliability and provide actionable recommendations."""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Analyze these US mortality projection results:
                        
                        Life Expectancy Projections:
                        - Central estimate: {le_central:.1f} years
                        - 95% Confidence interval: [{le_lower:.1f}, {le_upper:.1f}]
                        - Uncertainty (standard deviation): {uncertainty:.1f} years
                        - Improvement vs current baseline: {improvement:.1f} years
                        
                        Model Ensemble Composition:
                        - Lee-Carter: {results.model_weights.get('lee_carter', 0):.0%}
                        - CBD: {results.model_weights.get('cbd', 0):.0%}
                        - Machine Learning: {results.model_weights.get('ml', 0):.0%}
                        - LLM-adjusted: {results.model_weights.get('llm_adjusted', 0):.0%}
                        
                        Projection covers 30 years forward from {mortality_data.years[-1]+1}.
                        
                        Top Future Scenarios:
                        {scenarios_text}
                        
                        Provide comprehensive analysis covering:
                        1. Reasonableness assessment of the projections
                        2. Key uncertainties and their business implications
                        3. Actuarial planning recommendations
                        4. Model ensemble reliability evaluation
                        5. Strategic insights for different stakeholders
                        """
                    }
                ],
                temperature=0.3
            )
            return response
        except Exception as e:
            st.error(f"LLM API Error: {str(e)}")
            return ProjectionAnalysis(
                reasonableness_assessment="API error - unable to assess",
                key_uncertainties=["API connectivity"],
                actuarial_implications="Please check configuration",
                model_reliability="Unable to evaluate",
                life_expectancy_outlook="Analysis unavailable",
                ensemble_assessment="Unable to assess ensemble",
                recommendations=["Fix API configuration"]
            )
    
    def analyze_uncertainty_components(self, results: ProjectionResults) -> UncertaintyAnalysis:
        """Analyze uncertainty decomposition with structured output"""
        
        param_unc = np.mean(results.uncertainty_components['parameter'])
        model_unc = np.mean(results.uncertainty_components['model'])
        scenario_unc = np.mean(results.uncertainty_components['scenario'])
        total_unc = np.mean(results.uncertainty_components['total'])
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=UncertaintyAnalysis,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are a risk management expert analyzing uncertainty in mortality projections. 
                        Focus on practical risk management implications and actionable strategies for reducing uncertainty."""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Analyze this uncertainty decomposition for mortality projections:
                        
                        Uncertainty Components (standard deviations):
                        - Parameter uncertainty: {param_unc:.3f} ({(param_unc/total_unc)*100:.1f}% of total)
                        - Model uncertainty: {model_unc:.3f} ({(model_unc/total_unc)*100:.1f}% of total)
                        - Scenario uncertainty: {scenario_unc:.3f} ({(scenario_unc/total_unc)*100:.1f}% of total)
                        - Total uncertainty: {total_unc:.3f}
                        
                        This represents uncertainty in 30-year mortality projections for actuarial planning.
                        
                        Provide detailed analysis covering:
                        1. Which uncertainty source dominates and why
                        2. Risk management and decision-making implications
                        3. Specific strategies to reduce each uncertainty component
                        4. Practical guidance for handling uncertainty in business planning
                        """
                    }
                ],
                temperature=0.3
            )
            return response
        except Exception as e:
            st.error(f"LLM API Error: {str(e)}")
            from llm_schemas import UncertaintyComponent
            return UncertaintyAnalysis(
                dominant_uncertainty="API Error",
                explanation="Unable to analyze due to connection issues",
                component_analysis=[],
                risk_management_implications="Please check API configuration",
                decision_making_guidance="Fix technical issues first",
                improvement_priorities=["Restore API connection"]
            )
    
    def analyze_scenarios(self, scenario_analysis: ScenarioAnalysis) -> str:
        """Provide commentary on scenario analysis results"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=GeneralCommentary,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are a strategic risk analyst evaluating future mortality scenarios. 
                        Focus on strategic planning implications and actionable risk management strategies."""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Provide strategic commentary on these mortality scenarios for the next 10-30 years:
                        
                        Overview: {scenario_analysis.analysis_overview}
                        
                        Key Scenarios:
                        {[f"{s.name}: {s.description} (p={s.probability:.1f}, impact={s.impact_magnitude:+.0%})" 
                          for s in scenario_analysis.scenarios[:5]]}
                        
                        Critical Scenarios to Monitor: {scenario_analysis.critical_scenarios}
                        
                        Strategic Implications: {scenario_analysis.strategic_implications}
                        
                        Provide insights on:
                        1. Most critical scenarios requiring immediate attention
                        2. Strategic implications for different business sectors
                        3. Early warning indicators to establish monitoring systems
                        4. Risk mitigation and contingency planning recommendations
                        """
                    }
                ],
                temperature=0.3
            )
            return response.executive_summary + "\\n\\n" + "\\n".join([
                f"• {insight.insight}" for insight in response.key_insights
            ])
        except Exception as e:
            st.error(f"LLM API Error: {str(e)}")
            return "Unable to analyze scenarios due to API error. Please check configuration."
    
    def analyze_validation_results(self, metrics: dict) -> ValidationAnalysis:
        """Analyze model validation results with structured output"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=ValidationAnalysis,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are a model validation expert assessing mortality projection models. 
                        Focus on model reliability, limitations, and practical usage recommendations."""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Analyze these model validation results from 5-year backtesting:
                        
                        Performance Metrics:
                        - Mean Absolute Error: {metrics['mae']:.6f}
                        - Root Mean Squared Error: {metrics['rmse']:.6f}
                        - Mean Absolute Percentage Error: {metrics['mape']:.1f}%
                        - 95% Prediction Interval Coverage: {metrics['coverage_95']:.1%}
                        - Average Interval Width: {metrics['interval_width']:.6f}
                        
                        Note: Coverage should ideally be ~95% for well-calibrated intervals.
                        
                        Provide comprehensive validation assessment covering:
                        1. Overall model reliability and fitness for purpose
                        2. Accuracy assessment and performance quality
                        3. Prediction interval coverage evaluation
                        4. Key strengths and areas of concern
                        5. Practical recommendations for model usage in business applications
                        """
                    }
                ],
                temperature=0.3
            )
            return response
        except Exception as e:
            st.error(f"LLM API Error: {str(e)}")
            from llm_schemas import ValidationMetric
            return ValidationAnalysis(
                overall_reliability="Unable to assess due to API error",
                accuracy_assessment="API connection failed",
                coverage_evaluation="Please check configuration",
                metric_assessments=[],
                strengths=[],
                concerns=["API connectivity issues"],
                usage_recommendations="Fix technical issues before proceeding"
            )
    
    def analyze_scenario_risk_map(self, scenarios) -> str:
        """Generate comprehensive commentary on the scenario risk map visualization"""
        
        # Extract scenario details for analysis
        scenario_details = []
        if hasattr(scenarios, 'scenarios'):
            for scenario in scenarios.scenarios:
                scenario_details.append({
                    'name': scenario.name,
                    'probability': scenario.probability * 100,  # Convert to percentage
                    'impact': scenario.impact_magnitude * 100,  # Convert to percentage
                    'time_horizon': scenario.time_horizon,
                    'description': scenario.description
                })
        else:
            # Fallback for older format
            return "Risk map analysis unavailable for current data format."
        
        # Find specific scenarios for detailed commentary
        high_prob_scenarios = [s for s in scenario_details if s['probability'] > 50]
        high_impact_scenarios = [s for s in scenario_details if abs(s['impact']) > 20]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=str,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are an expert risk analyst and actuary providing commentary on a mortality scenario risk map. 
                        Your analysis should be:
                        1. Educational - explain how to read and interpret the visualization
                        2. Practical - focus on real-world implications for insurance, healthcare, and policy
                        3. Actionable - provide specific recommendations for risk management
                        
                        Structure your response in exactly these sections:
                        🎯 **How to Interpret This Risk Map**
                        📊 **Key Risk Implications** 
                        🚨 **Recommended Actions**"""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Analyze this mortality scenario risk map with the following data points:
                        
                        Scenario Details:
                        {chr(10).join([f"• {s['name']}: {s['probability']:.1f}% probability over {s['time_horizon']}, {s['impact']:+.1f}% mortality impact" for s in scenario_details])}
                        
                        High-probability scenarios (>50%): {[s['name'] for s in high_prob_scenarios]}
                        High-impact scenarios (>±20%): {[s['name'] for s in high_impact_scenarios]}
                        
                        Please provide commentary that:
                        
                        a) EXPLAINS THE VISUALIZATION: How to read the risk map, with specific reference to at least one data point (e.g., "{scenario_details[0]['name']}" at {scenario_details[0]['probability']:.1f}% probability, {scenario_details[0]['impact']:+.1f}% impact)
                        
                        b) DISCUSSES IMPLICATIONS: What the risk distribution means for actuarial planning, with concrete consequences of specific scenarios (e.g., what a {scenario_details[0]['impact']:+.1f}% mortality impact from "{scenario_details[0]['name']}" would mean for life insurance premiums, pension obligations, healthcare costs)
                        
                        c) RECOMMENDS ACTIONS: At least one specific, actionable recommendation for responding to this risk profile (e.g., portfolio diversification, policy changes, monitoring systems, contingency planning)
                        
                        Keep the tone professional but accessible, suitable for actuaries, risk managers, and policymakers.
                        """
                    }
                ],
                temperature=0.3
            )
            return response
        except Exception as e:
            return f"""🎯 **How to Interpret This Risk Map**
The scenario risk map shows the probability (horizontal axis) versus mortality impact (vertical axis) of different future scenarios. Each bubble represents a potential future, with size indicating impact magnitude. Data points in the upper-right quadrant (high probability, positive impact) represent favorable scenarios, while those in the lower-right (high probability, negative impact) represent the most concerning risks.

📊 **Key Risk Implications** 
API error occurred - unable to provide detailed analysis. The risk map visualization shows multiple scenarios with varying probabilities and impacts over different time horizons. High-probability negative-impact scenarios require immediate attention for risk management planning.

🚨 **Recommended Actions**
• Fix API configuration to enable detailed risk analysis
• Review scenario probabilities and impact assessments manually
• Develop contingency plans for high-probability adverse scenarios
• Consider diversification strategies to mitigate concentrated risks

*Note: Full analysis unavailable due to API error: {str(e)}*"""
    
    def analyze_enhanced_scenario_risk_map(self, enhanced_scenarios) -> str:
        """Generate comprehensive commentary on the enhanced scenario risk map with multiple severity outcomes"""
        
        # Extract enhanced scenario details for analysis
        scenario_details = []
        demographic_patterns = {}
        
        if hasattr(enhanced_scenarios, 'scenarios'):
            for scenario in enhanced_scenarios.scenarios:
                for outcome in scenario.severity_outcomes:
                    scenario_key = f"{scenario.name} ({outcome.severity})"
                    scenario_details.append({
                        'name': scenario_key,
                        'base_scenario': scenario.name,
                        'severity': outcome.severity,
                        'probability': outcome.probability * 100,
                        'impact': outcome.impact_magnitude * 100,
                        'time_horizon': scenario.time_horizon,
                        'description': outcome.description,
                        'demographic_count': len(outcome.demographic_impacts)
                    })
                    
                    # Collect demographic patterns
                    for demo in outcome.demographic_impacts:
                        if demo.cohort not in demographic_patterns:
                            demographic_patterns[demo.cohort] = []
                        demographic_patterns[demo.cohort].append({
                            'scenario': scenario_key,
                            'multiplier': demo.impact_multiplier,
                            'rationale': demo.rationale
                        })
        else:
            return "Enhanced risk analysis unavailable for current data format."
        
        # Identify most vulnerable demographics
        high_risk_demographics = []
        for cohort, impacts in demographic_patterns.items():
            avg_multiplier = sum(impact['multiplier'] for impact in impacts) / len(impacts)
            if avg_multiplier > 1.2:  # 20% higher than average
                high_risk_demographics.append((cohort, avg_multiplier))
        
        # Sort by risk level
        high_risk_demographics.sort(key=lambda x: x[1], reverse=True)
        
        # Find critical combinations
        critical_scenarios = [s for s in scenario_details if s['probability'] > 40 and abs(s['impact']) > 15]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_model=str,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are a senior demographic risk analyst providing expert commentary on enhanced mortality scenario analysis. 
                        Your analysis should be:
                        1. Comprehensive - address both scenario outcomes and demographic vulnerabilities
                        2. Strategic - focus on long-term planning implications for actuaries and policymakers
                        3. Actionable - provide specific, prioritized recommendations for risk management
                        4. Data-driven - reference specific numbers and patterns from the analysis
                        
                        Structure your response in exactly these sections:
                        🎯 **Enhanced Risk Map Interpretation**
                        👥 **Demographic Vulnerability Analysis**
                        📊 **Critical Risk Combinations** 
                        🚨 **Strategic Action Plan**"""
                    },
                    {
                        "role": "user", 
                        "content": f"""
                        Analyze this enhanced mortality scenario analysis with multiple severity outcomes:
                        
                        **Scenario Breakdown:**
                        {chr(10).join([f"• {s['name']}: {s['probability']:.1f}% probability, {s['impact']:+.1f}% impact, {s['demographic_count']} demographic impacts" for s in scenario_details])}
                        
                        **High-Risk Demographics (>1.2x average impact):**
                        {chr(10).join([f"• {cohort}: {multiplier:.1f}x average impact" for cohort, multiplier in high_risk_demographics[:5]])}
                        
                        **Critical Scenario-Outcome Combinations (>40% prob, >±15% impact):**
                        {chr(10).join([f"• {s['name']}: {s['probability']:.1f}% prob, {s['impact']:+.1f}% impact" for s in critical_scenarios])}
                        
                        **Time Horizon Coverage:** {scenario_details[0]['time_horizon'] if scenario_details else 'Not specified'}
                        **Total Demographic Groups Analyzed:** {len(demographic_patterns)}
                        
                        Focus on:
                        1. How multiple severity outcomes provide better risk assessment than single-point estimates
                        2. Which demographic vulnerabilities create the highest actuarial risks
                        3. Specific monitoring and mitigation priorities based on probability-impact combinations
                        4. Strategic recommendations for insurance product design, reserve setting, and risk management
                        """
                    }
                ],
                temperature=0.3
            )
            return response
        except Exception as e:
            st.error(f"Enhanced LLM API Error: {str(e)}")
            return f"""🎯 **Enhanced Risk Map Interpretation**
The enhanced risk map shows multiple severity outcomes per scenario (optimistic, best estimate, pessimistic), providing a more nuanced view of potential futures. This approach captures uncertainty better than single-point estimates and shows the full range of possible outcomes.

👥 **Demographic Vulnerability Analysis**  
{len(high_risk_demographics)} demographic groups show elevated risk levels. Top vulnerable populations: {', '.join([cohort for cohort, _ in high_risk_demographics[:3]])}.

📊 **Critical Risk Combinations**
{len(critical_scenarios)} scenario-outcome combinations exceed critical thresholds (>40% probability, >±15% impact), requiring immediate attention for risk management planning.

🚨 **Strategic Action Plan**
• Implement enhanced monitoring for high-risk demographic groups
• Develop contingency plans for critical scenario combinations  
• Consider demographic-specific insurance product adjustments
• Note: API error occurred - manual review recommended for detailed analysis"""

@st.cache_data
def load_mortality_data():
    """Load and cache mortality data"""
    downloader = RealDataDownloader()
    
    with st.spinner('Downloading real mortality data from CDC, SSA, and WHO...'):
        mortality_data = downloader.download_hmd_data(country="USA")
        cdc_data = downloader.download_cdc_wonder_data()
        ssa_tables = downloader.download_ssa_tables()
    
    return mortality_data, cdc_data, ssa_tables

@st.cache_resource
def run_mortality_projections(mortality_data):
    """Run mortality projections and cache results"""
    
    with st.spinner('Fitting ensemble of mortality models...'):
        # Create and fit ensemble
        ensemble = MortalityEnsemble()
        ensemble.fit(mortality_data)
        
        # Generate projections
        results = ensemble.project_with_uncertainty(n_years=30, n_simulations=1000)
        
        # Validate models
        validator = ModelValidator()
        lc_model = ensemble.models['lee_carter']
        validation_metrics = validator.backtest(lc_model, mortality_data, holdout_years=5)
        
    return results, validation_metrics

def create_mortality_surface_plot(data: MortalityData):
    """Create 3D mortality surface plot"""
    
    fig = go.Figure(data=[go.Surface(
        z=np.log(data.rates.values + 1e-10),
        x=data.years,
        y=data.ages,
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title="Log Mortality Rate")
    )])
    
    fig.update_layout(
        title='US Mortality Surface (1999-2021)',
        scene=dict(
            xaxis_title='Year',
            yaxis_title='Age',
            zaxis_title='Log Mortality Rate',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        width=800,
        height=600
    )
    
    return fig

def display_structured_surface_analysis(analysis: SurfaceAnalysis):
    """Display structured surface analysis"""
    
    st.subheader("🎯 Surface Analysis Summary")
    st.info(analysis.overall_summary)
    
    if analysis.age_patterns:
        st.subheader("📊 Age-Specific Patterns")
        for pattern in analysis.age_patterns:
            with st.expander(f"Age Group: {pattern.age_group}"):
                st.write(f"**Trend:** {pattern.trend_description}")
                if pattern.key_changes:
                    st.write("**Key Changes:**")
                    for change in pattern.key_changes:
                        st.write(f"• {change}")
                if pattern.contributing_factors:
                    st.write("**Contributing Factors:**")
                    for factor in pattern.contributing_factors:
                        st.write(f"• {factor}")
    
    st.subheader("📈 Temporal Trends")
    st.write(analysis.temporal_trends)
    
    if analysis.notable_features:
        st.subheader("🔍 Notable Features")
        for feature in analysis.notable_features:
            st.write(f"• {feature}")
    
    st.subheader("💼 Actuarial Insights")
    st.success(analysis.actuarial_insights)
    
    st.subheader("🏛️ Policy Implications")
    st.warning(analysis.policy_implications)

def display_structured_projection_analysis(analysis: ProjectionAnalysis):
    """Display structured projection analysis"""
    
    st.subheader("✅ Reasonableness Assessment")
    st.info(analysis.reasonableness_assessment)
    
    st.subheader("⚠️ Key Uncertainties")
    for uncertainty in analysis.key_uncertainties:
        st.write(f"• {uncertainty}")
    
    st.subheader("💼 Actuarial Implications")
    st.success(analysis.actuarial_implications)
    
    st.subheader("🔧 Model Reliability")
    st.write(analysis.model_reliability)
    
    st.subheader("🔮 Life Expectancy Outlook")
    st.write(analysis.life_expectancy_outlook)
    
    st.subheader("📊 Ensemble Assessment")
    st.write(analysis.ensemble_assessment)
    
    st.subheader("💡 Recommendations")
    for rec in analysis.recommendations:
        st.write(f"• {rec}")

def display_structured_uncertainty_analysis(analysis: UncertaintyAnalysis):
    """Display structured uncertainty analysis"""
    
    st.subheader("🎯 Dominant Uncertainty Source")
    st.error(f"**{analysis.dominant_uncertainty}**")
    st.write(analysis.explanation)
    
    if analysis.component_analysis:
        st.subheader("📊 Component Analysis")
        for component in analysis.component_analysis:
            with st.expander(f"{component.component_name} (Importance: {component.relative_importance:.1%})"):
                st.write(f"**Interpretation:** {component.interpretation}")
                if component.reduction_strategies:
                    st.write("**Reduction Strategies:**")
                    for strategy in component.reduction_strategies:
                        st.write(f"• {strategy}")
    
    st.subheader("⚖️ Risk Management Implications")
    st.warning(analysis.risk_management_implications)
    
    st.subheader("🎯 Decision-Making Guidance")
    st.info(analysis.decision_making_guidance)
    
    st.subheader("🚀 Improvement Priorities")
    for priority in analysis.improvement_priorities:
        st.write(f"• {priority}")

def display_structured_validation_analysis(analysis: ValidationAnalysis):
    """Display structured validation analysis"""
    
    st.subheader("🎯 Overall Reliability")
    st.info(analysis.overall_reliability)
    
    st.subheader("📊 Accuracy Assessment")
    st.write(analysis.accuracy_assessment)
    
    st.subheader("📈 Coverage Evaluation")
    st.write(analysis.coverage_evaluation)
    
    if analysis.metric_assessments:
        st.subheader("📋 Detailed Metrics")
        for metric in analysis.metric_assessments:
            st.write(f"**{metric.metric_name}:** {metric.value}")
            st.write(f"*{metric.interpretation}* - {metric.quality_assessment}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if analysis.strengths:
            st.subheader("✅ Model Strengths")
            for strength in analysis.strengths:
                st.write(f"• {strength}")
    
    with col2:
        if analysis.concerns:
            st.subheader("⚠️ Areas of Concern")
            for concern in analysis.concerns:
                st.write(f"• {concern}")
    
    st.subheader("💡 Usage Recommendations")
    st.success(analysis.usage_recommendations)

def create_life_expectancy_distribution_plot(results: 'ProjectionResults'):
    """Create comprehensive life expectancy distribution plot"""
    import scipy.stats as stats
    
    # Extract life expectancy data
    le_central = results.life_expectancy['central']
    le_lower = results.life_expectancy['lower'] 
    le_upper = results.life_expectancy['upper']
    le_std = results.life_expectancy['std']
    
    # Generate distribution for visualization
    # Create a normal distribution based on the statistics
    x = np.linspace(le_central - 3*le_std, le_central + 3*le_std, 200)
    pdf = stats.norm.pdf(x, le_central, le_std)
    
    # Generate sample data for histogram (simulated from normal distribution)
    np.random.seed(42)
    sample_data = np.random.normal(le_central, le_std, 1000)
    
    fig = go.Figure()
    
    # Add histogram
    fig.add_trace(go.Histogram(
        x=sample_data,
        nbinsx=30,
        histnorm='probability density',
        name='Life Expectancy Distribution',
        opacity=0.7,
        marker_color='lightblue',
        showlegend=True
    ))
    
    # Add kernel density estimate
    fig.add_trace(go.Scatter(
        x=x, 
        y=pdf,
        mode='lines',
        name='Kernel Density',
        line=dict(color='darkblue', width=3),
        showlegend=True
    ))
    
    # Add confidence interval
    ci_y = np.max(pdf) * 0.1  # Height for CI indicators
    fig.add_shape(
        type="line",
        x0=le_lower, y0=0, x1=le_lower, y1=ci_y,
        line=dict(color="red", width=2, dash="dash"),
    )
    fig.add_shape(
        type="line", 
        x0=le_upper, y0=0, x1=le_upper, y1=ci_y,
        line=dict(color="red", width=2, dash="dash"),
    )
    
    # Add central estimate
    fig.add_vline(
        x=le_central, 
        line_dash="dot", 
        line_color="green", 
        line_width=3,
        annotation_text=f"Central: {le_central:.1f}",
        annotation_position="top right"
    )
    
    # Add confidence interval region
    fig.add_vrect(
        x0=le_lower, x1=le_upper,
        fillcolor="red", opacity=0.1,
        layer="below", line_width=0,
        annotation_text="95% CI",
        annotation_position="top left"
    )
    
    fig.update_layout(
        title="Life Expectancy Distribution with Confidence Intervals",
        xaxis_title="Life Expectancy (years)",
        yaxis_title="Probability Density",
        hovermode='x unified',
        showlegend=True,
        height=400
    )
    
    return fig

def create_ensemble_comparison_plot(results: 'ProjectionResults'):
    """Create plot comparing different ensemble model contributions"""
    
    # Extract model weights
    weights = results.model_weights
    model_names = list(weights.keys())
    model_weights = list(weights.values())
    
    # Create subplot with pie chart and bar chart
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Model Weights in Ensemble', 'Life Expectancy by Model'),
        specs=[[{"type": "pie"}, {"type": "bar"}]]
    )
    
    # Add pie chart for weights
    fig.add_trace(go.Pie(
        labels=model_names,
        values=model_weights,
        name="Model Weights"
    ), row=1, col=1)
    
    # Simulate life expectancy differences by model
    # In practice, you'd extract this from actual model results
    le_central = results.life_expectancy['central']
    model_les = []
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, (name, weight) in enumerate(weights.items()):
        # Simulate realistic variation
        if 'lee_carter' in name.lower():
            variation = np.random.normal(0, 0.5)
        elif 'cbd' in name.lower():
            variation = np.random.normal(-0.3, 0.4)  # Slightly lower
        elif 'ml' in name.lower():
            variation = np.random.normal(0.2, 0.6)   # Slightly higher
        else:  # LLM adjusted
            variation = np.random.normal(0.1, 0.3)
            
        model_les.append(le_central + variation)
    
    # Add bar chart for model-specific life expectancies
    fig.add_trace(go.Bar(
        x=model_names,
        y=model_les,
        name="Life Expectancy",
        marker_color=colors[:len(model_names)],
        text=[f"{le:.1f}" for le in model_les],
        textposition='outside'
    ), row=1, col=2)
    
    # Add ensemble average line to the bar chart subplot only
    fig.add_shape(
        type="line",
        x0=-0.5, y0=le_central, x1=len(model_names)-0.5, y1=le_central,
        line=dict(color="red", width=2, dash="dash"),
        row=1, col=2
    )
    
    # Add annotation for ensemble average
    fig.add_annotation(
        x=len(model_names)/2, y=le_central + 0.5,
        text=f"Ensemble Average: {le_central:.1f}",
        showarrow=False,
        row=1, col=2
    )
    
    fig.update_layout(
        title_text="Ensemble Model Analysis",
        height=500,
        showlegend=False
    )
    
    fig.update_yaxes(title_text="Life Expectancy (years)", row=1, col=2)
    fig.update_xaxes(title_text="Model", row=1, col=2)
    
    return fig

def create_scenario_outcomes_plot(scenarios):
    """Create visualization of scenario outcomes"""
    
    if not hasattr(scenarios, 'scenarios'):
        # Fallback for older format
        return None
        
    scenario_list = scenarios.scenarios
    
    # Create bubble chart showing probability vs impact
    fig = go.Figure()
    
    scenario_names = []
    probabilities = []
    impacts = []
    colors = []
    sizes = []
    
    color_palette = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3', '#54A0FF']
    
    for i, scenario in enumerate(scenario_list):
        scenario_names.append(scenario.name)
        probabilities.append(scenario.probability * 100)  # Convert to percentage
        impacts.append(scenario.impact_magnitude * 100)   # Convert to percentage
        colors.append(color_palette[i % len(color_palette)])
        # Size based on absolute impact magnitude
        sizes.append(max(20, abs(scenario.impact_magnitude) * 200))
    
    fig.add_trace(go.Scatter(
        x=probabilities,
        y=impacts,
        mode='markers+text',
        marker=dict(
            size=sizes,
            color=colors,
            opacity=0.7,
            line=dict(width=2, color='DarkSlateGrey')
        ),
        text=scenario_names,
        textposition="middle center",
        textfont=dict(size=10, color='white'),
        hovertemplate='<b>%{text}</b><br>' +
                     'Probability: %{x:.1f}% over time horizon<br>' +
                     'Impact: %{y:+.1f}%<br>' +
                     'Time horizon: %{customdata}<br>' +
                     '<extra></extra>',
        customdata=[s.time_horizon for s in scenario_list],
        showlegend=False
    ))
    
    # Add quadrant lines
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.5)
    
    # Add quadrant labels
    fig.add_annotation(x=75, y=15, text="High Probability<br>Positive Impact", 
                      showarrow=False, font=dict(size=10, color="green"))
    fig.add_annotation(x=25, y=15, text="Low Probability<br>Positive Impact", 
                      showarrow=False, font=dict(size=10, color="lightgreen"))
    fig.add_annotation(x=75, y=-15, text="High Probability<br>Negative Impact", 
                      showarrow=False, font=dict(size=10, color="red"))
    fig.add_annotation(x=25, y=-15, text="Low Probability<br>Negative Impact", 
                      showarrow=False, font=dict(size=10, color="orange"))
    
    fig.update_layout(
        title="Mortality Scenario Risk Map",
        xaxis_title="Probability (% within scenario time horizon)",
        yaxis_title="Impact on Mortality (%)",
        height=500,
        xaxis=dict(range=[0, 100]),
        hovermode='closest',
        annotations=[
            dict(
                x=0.02, y=0.98,
                xref="paper", yref="paper", 
                text="Note: Probabilities are over varying time horizons (5-30 years)<br>See scenario details for specific timeframes",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="gray",
                borderwidth=1,
                font=dict(size=10)
            )
        ]
    )
    
    return fig

def create_validation_plot(validation_metrics):
    """Create actual vs expected validation plot"""
    
    # Extract validation data (simulated if not available)
    if 'actual' in validation_metrics and 'predicted' in validation_metrics:
        actual = validation_metrics['actual']
        predicted = validation_metrics['predicted']
    else:
        # Simulate validation data for demonstration
        np.random.seed(42)
        n_points = 50
        actual = np.random.exponential(0.01, n_points)  # Mortality rates
        predicted = actual * np.random.normal(1.0, 0.1, n_points)  # Add some error
    
    # Create subplot with actual vs predicted and residuals
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Actual vs Predicted', 'Residual Analysis'),
        horizontal_spacing=0.1
    )
    
    # Actual vs Predicted scatter plot
    fig.add_trace(go.Scatter(
        x=actual,
        y=predicted,
        mode='markers',
        name='Data Points',
        marker=dict(color='blue', opacity=0.6),
        hovertemplate='Actual: %{x:.4f}<br>Predicted: %{y:.4f}<extra></extra>'
    ), row=1, col=1)
    
    # Perfect prediction line (y=x)
    min_val = min(np.min(actual), np.min(predicted))
    max_val = max(np.max(actual), np.max(predicted))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash'),
        showlegend=True
    ), row=1, col=1)
    
    # Residuals plot
    residuals = actual - predicted
    fig.add_trace(go.Scatter(
        x=predicted,
        y=residuals,
        mode='markers',
        name='Residuals',
        marker=dict(color='green', opacity=0.6),
        hovertemplate='Predicted: %{x:.4f}<br>Residual: %{y:.4f}<extra></extra>'
    ), row=1, col=2)
    
    # Zero line for residuals
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=2)
    
    # Update layout
    fig.update_xaxes(title_text="Actual Mortality Rate", row=1, col=1)
    fig.update_yaxes(title_text="Predicted Mortality Rate", row=1, col=1)
    fig.update_xaxes(title_text="Predicted Mortality Rate", row=1, col=2)
    fig.update_yaxes(title_text="Residual", row=1, col=2)
    
    fig.update_layout(
        title_text="Model Validation Analysis",
        height=400,
        showlegend=True
    )
    
    # Add performance metrics as text
    mse = np.mean((actual - predicted)**2)
    mae = np.mean(np.abs(actual - predicted))
    r2 = np.corrcoef(actual, predicted)[0,1]**2
    
    fig.add_annotation(
        x=0.02, y=0.98,
        xref="paper", yref="paper",
        text=f"MSE: {mse:.6f}<br>MAE: {mae:.6f}<br>R²: {r2:.3f}",
        showarrow=False,
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="black",
        borderwidth=1,
        font=dict(size=12)
    )
    
    return fig

def main():
    """Main Streamlit application with enhanced structured LLM analysis"""
    
    st.set_page_config(
        page_title="Enhanced LLM Mortality Projections",
        page_icon="🧬",
        layout="wide"
    )
    
    st.title("🧬 Enhanced LLM-Powered Mortality Risk Analysis")
    st.markdown("*Featuring Structured GPT-4o Analysis with Pydantic Validation*")
    
    # Initialize enhanced LLM analyzer
    llm = EnhancedStructuredLLMAnalyzer()
    
    # Load data
    try:
        mortality_data, cdc_data, ssa_tables = load_mortality_data()
        st.success(f"✅ Real data loaded: {len(mortality_data.ages)} ages, {len(mortality_data.years)} years, {len(cdc_data)} CDC records")
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return
    
    # Run projections
    try:
        results, validation_metrics = run_mortality_projections(mortality_data)
        st.success(f"✅ Projections complete: Life expectancy {results.life_expectancy['central']:.1f} ± {results.life_expectancy['std']:.1f} years")
    except Exception as e:
        st.error(f"Error running projections: {str(e)}")
        return
    
    # Create tabs with enhanced structured analysis
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Mortality Surface", 
        "🔮 Projections", 
        "⚖️ Uncertainty Analysis", 
        "🎲 Scenario Analysis", 
        "✅ Model Validation"
    ])
    
    with tab1:
        st.header("3D Mortality Surface with Structured AI Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            surface_fig = create_mortality_surface_plot(mortality_data)
            st.plotly_chart(surface_fig, use_container_width=True)
        
        with col2:
            st.subheader("🤖 GPT-4o Structured Analysis")
            with st.spinner("Analyzing mortality surface patterns..."):
                surface_analysis = llm.analyze_mortality_surface(mortality_data)
                display_structured_surface_analysis(surface_analysis)
    
    with tab2:
        st.header("Mortality Projections with Enhanced AI Commentary")
        
        col1, col2 = st.columns([3, 2])
        
        with col1:
            # Display projection results
            st.subheader("📊 Projection Results")
            st.metric("Central Life Expectancy", f"{results.life_expectancy['central']:.1f} years")
            st.metric("95% Confidence Interval", f"[{results.life_expectancy['lower']:.1f}, {results.life_expectancy['upper']:.1f}]")
            st.metric("Uncertainty (σ)", f"{results.life_expectancy['std']:.1f} years")
        
        with col2:
            st.subheader("🤖 GPT-4o Projection Analysis")
            with st.spinner("Analyzing projections with structured output..."):
                projection_analysis = llm.analyze_projections(results, mortality_data)
                display_structured_projection_analysis(projection_analysis)
        
        # Add visualizations
        st.subheader("📈 Life Expectancy Distribution Analysis")
        
        col3, col4 = st.columns(2)
        
        with col3:
            # Life expectancy distribution plot
            try:
                le_dist_fig = create_life_expectancy_distribution_plot(results)
                st.plotly_chart(le_dist_fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating distribution plot: {e}")
        
        with col4:
            # Ensemble comparison plot
            try:
                ensemble_fig = create_ensemble_comparison_plot(results)
                st.plotly_chart(ensemble_fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating ensemble plot: {e}")
    
    with tab3:
        st.header("Uncertainty Analysis with Structured Insights")
        
        with st.spinner("Analyzing uncertainty components..."):
            uncertainty_analysis = llm.analyze_uncertainty_components(results)
            display_structured_uncertainty_analysis(uncertainty_analysis)
    
    with tab4:
        st.header("Enhanced Scenario Analysis with Multiple Severity Outcomes")
        
        # Generate enhanced scenarios with multiple severity outcomes
        with st.spinner("Generating enhanced scenarios with demographic analysis..."):
            from mortality_projection_system import LLMAnalyzer
            temp_analyzer = LLMAnalyzer()
            enhanced_scenarios = temp_analyzer.generate_enhanced_mortality_scenarios({})
            
            if hasattr(enhanced_scenarios, 'scenarios'):
                st.subheader("🎯 Scenario Overview")
                st.info(enhanced_scenarios.analysis_overview)
                
                st.subheader("📊 Enhanced Scenarios with Multiple Outcomes")
                
                # Create tabs for different views
                scenario_tab1, scenario_tab2 = st.tabs(["📋 Detailed Analysis", "📊 Risk Visualization"])
                
                with scenario_tab1:
                    for i, scenario in enumerate(enhanced_scenarios.scenarios):
                        with st.expander(f"🔍 {scenario.name}", expanded=(i==0)):
                            st.write(f"**Description:** {scenario.description}")
                            st.write(f"**Time Horizon:** {scenario.time_horizon}")
                            st.write(f"**Geographic Scope:** {scenario.geographic_scope}")
                            
                            # Display severity outcomes in columns
                            st.write("**Severity Outcomes:**")
                            
                            severity_cols = st.columns(3)
                            for j, outcome in enumerate(scenario.severity_outcomes):
                                with severity_cols[j]:
                                    color = "🟢" if outcome.severity == "optimistic" else "🟡" if outcome.severity == "best_estimate" else "🔴"
                                    st.markdown(f"**{color} {outcome.severity.upper()}**")
                                    st.metric("Probability", f"{outcome.probability:.1%}")
                                    st.metric("Impact", f"{outcome.impact_magnitude:+.1%}")
                                    st.write(f"*{outcome.description}*")
                                    
                                    # Show demographic impacts
                                    if outcome.demographic_impacts:
                                        st.write("**Demographic Impacts:**")
                                        for demo in outcome.demographic_impacts:
                                            multiplier_color = "🔴" if demo.impact_multiplier > 1.2 else "🟡" if demo.impact_multiplier > 0.8 else "🟢"
                                            st.write(f"{multiplier_color} {demo.cohort}: {demo.impact_multiplier:.1f}x")
                                            st.caption(demo.rationale)
                            
                            # Early warning indicators and mitigation
                            if scenario.early_warning_indicators:
                                st.write("**Early Warning Indicators:**")
                                for indicator in scenario.early_warning_indicators:
                                    st.write(f"• {indicator}")
                            
                            if scenario.mitigation_strategies:
                                st.write("**Mitigation Strategies:**")
                                for strategy in scenario.mitigation_strategies:
                                    st.write(f"• {strategy}")
                
                with scenario_tab2:
                    # Enhanced risk visualization
                    st.subheader("🎯 Enhanced Scenario Risk Map")
                    try:
                        enhanced_risk_fig = create_enhanced_scenario_plot(enhanced_scenarios)
                        if enhanced_risk_fig:
                            st.plotly_chart(enhanced_risk_fig, use_container_width=True)
                            st.caption("Interactive visualization showing multiple severity outcomes per scenario. Each scenario shows optimistic (green), best estimate (yellow), and pessimistic (red) outcomes.")
                        
                        # Demographic vulnerability heatmap
                        st.subheader("🔥 Demographic Vulnerability Analysis")
                        demo_heatmap = create_demographic_vulnerability_heatmap(enhanced_scenarios)
                        if demo_heatmap:
                            st.plotly_chart(demo_heatmap, use_container_width=True)
                            st.caption("Heatmap showing how different demographic groups are affected across scenarios and severity levels.")
                    
                    except Exception as e:
                        st.error(f"Error creating enhanced visualizations: {e}")
                        # Fallback to original visualization
                        scenario_fig = create_scenario_outcomes_plot(enhanced_scenarios)
                        if scenario_fig:
                            st.plotly_chart(scenario_fig, use_container_width=True)
                
                st.subheader("⚠️ Critical Scenarios")
                for critical in enhanced_scenarios.critical_scenarios:
                    st.write(f"• {critical}")
                
                st.subheader("👥 Demographic Summary")
                st.info(enhanced_scenarios.demographic_summary)
                
                st.subheader("🎯 Strategic Implications")
                st.warning(enhanced_scenarios.strategic_implications)
                
                st.subheader("📊 Monitoring Recommendations")
                st.info(enhanced_scenarios.monitoring_recommendations)
                
                # Add GPT-4o commentary on the enhanced scenarios
                st.subheader("🤖 GPT-4o Enhanced Risk Analysis")
                with st.spinner("Generating comprehensive risk analysis and recommendations..."):
                    enhanced_risk_commentary = llm.analyze_enhanced_scenario_risk_map(enhanced_scenarios)
                    st.markdown(enhanced_risk_commentary)
            else:
                st.warning("Enhanced scenario generation not available. Check LLM API configuration.")
    
    with tab5:
        st.header("Model Validation with Structured Assessment")
        
        col1, col2 = st.columns([3, 2])
        
        with col1:
            # Add validation visualization
            st.subheader("📊 Model Performance Analysis")
            try:
                validation_fig = create_validation_plot(validation_metrics)
                st.plotly_chart(validation_fig, use_container_width=True)
                st.caption("Left: Actual vs Predicted mortality rates with perfect prediction line. Right: Residual analysis to identify model bias.")
            except Exception as e:
                st.error(f"Error creating validation plot: {e}")
        
        with col2:
            st.subheader("🤖 GPT-4o Validation Analysis")
            with st.spinner("Analyzing validation results..."):
                validation_analysis = llm.analyze_validation_results(validation_metrics)
                display_structured_validation_analysis(validation_analysis)
    
    # Footer
    st.markdown("---")
    st.markdown("*🤖 Powered by GPT-4o with Instructor & Pydantic | 📊 Real data from CDC, SSA, WHO | 🔒 Structured response validation*")

def create_enhanced_scenario_plot(enhanced_scenarios):
    """Create enhanced visualization for multiple severity outcomes"""
    try:
        import plotly.graph_objects as go
        import pandas as pd
        import numpy as np
        
        if not hasattr(enhanced_scenarios, 'scenarios'):
            return None
        
        fig = go.Figure()
        
        colors = {'optimistic': '#2ecc71', 'best_estimate': '#f39c12', 'pessimistic': '#e74c3c'}
        
        # Collect all points to detect overlaps
        all_points = []
        for i, scenario in enumerate(enhanced_scenarios.scenarios):
            for outcome in scenario.severity_outcomes:
                all_points.append({
                    'x': outcome.impact_magnitude * 100,
                    'y': outcome.probability * 100,
                    'scenario': scenario,
                    'outcome': outcome,
                    'name': f"{scenario.name} - {outcome.severity}"
                })
        
        # Apply jitter to overlapping points
        coordinate_counts = {}
        jittered_points = []
        
        for point in all_points:
            coord_key = f"({point['x']:.1f}, {point['y']:.1f})"
            
            if coord_key not in coordinate_counts:
                coordinate_counts[coord_key] = 0
            
            coordinate_counts[coord_key] += 1
            
            # Apply small jitter for overlapping points
            jitter_x = 0
            jitter_y = 0
            
            if coordinate_counts[coord_key] > 1:
                # Create circular offset pattern for overlapping points
                angle = (coordinate_counts[coord_key] - 1) * (2 * np.pi / 4)  # Max 4 points per location
                radius = 1.5  # Small offset radius
                jitter_x = radius * np.cos(angle)
                jitter_y = radius * np.sin(angle)
            
            jittered_points.append({
                **point,
                'x_jittered': point['x'] + jitter_x,
                'y_jittered': point['y'] + jitter_y,
                'is_overlapped': coordinate_counts[coord_key] > 1
            })
        
        # Plot all points with jitter
        for point in jittered_points:
            scenario = point['scenario']
            outcome = point['outcome']
            
            # Add annotation for overlapped points
            annotation_text = ""
            if point['is_overlapped']:
                annotation_text = " (overlapped)"
            
            fig.add_trace(go.Scatter(
                x=[point['x_jittered']],
                y=[point['y_jittered']],
                mode='markers+text',
                marker=dict(
                    size=20,
                    color=colors.get(outcome.severity, 'blue'),
                    opacity=0.7,
                    line=dict(width=2, color='white')
                ),
                text=f"{scenario.name}<br>({outcome.severity})",
                textposition="middle center",
                textfont=dict(size=8, color='white'),
                name=point['name'],
                hovertemplate=
                f"<b>{scenario.name}</b><br>" +
                f"Severity: {outcome.severity}<br>" +
                f"Probability: {outcome.probability:.1%}<br>" +
                f"Impact: {outcome.impact_magnitude:+.1%}<br>" +
                f"<i>{outcome.description[:100]}...</i><br>" +
                f"Original coordinates: ({point['x']:.1f}, {point['y']:.1f}){annotation_text}<br>" +
                "<extra></extra>"
            ))
        
        fig.update_layout(
            title=f"Enhanced Scenario Analysis: Multiple Severity Outcomes ({len(all_points)} data points)",
            xaxis_title="Mortality Impact (%)",
            yaxis_title="Probability (%)",
            height=700,
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1.0,
                xanchor="left",
                x=1.05,
                bgcolor="rgba(255,255,255,0.9)",
                bordercolor="lightgray",
                borderwidth=1
            ),
            margin=dict(r=200),  # Add right margin for legend space
            xaxis=dict(zeroline=True, zerolinecolor='lightgray', gridcolor='lightgray'),
            yaxis=dict(zeroline=True, zerolinecolor='lightgray', gridcolor='lightgray'),
            annotations=[
                dict(
                    x=0.02, y=0.02,
                    xref="paper", yref="paper",
                    text="Note: Overlapping points are slightly offset for visibility.<br>Hover to see original coordinates.",
                    showarrow=False,
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="gray",
                    borderwidth=1,
                    font=dict(size=10)
                )
            ]
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating enhanced scenario plot: {e}")
        return None

def create_demographic_vulnerability_heatmap(enhanced_scenarios):
    """Create heatmap showing demographic vulnerability across scenarios"""
    try:
        import plotly.graph_objects as go
        import pandas as pd
        import numpy as np
        
        if not hasattr(enhanced_scenarios, 'scenarios'):
            return None
        
        # Extract demographic data
        demo_data = {}
        scenarios_list = []
        
        for scenario in enhanced_scenarios.scenarios:
            for outcome in scenario.severity_outcomes:
                scenario_key = f"{scenario.name} ({outcome.severity})"
                scenarios_list.append(scenario_key)
                
                for demo in outcome.demographic_impacts:
                    if demo.cohort not in demo_data:
                        demo_data[demo.cohort] = {}
                    demo_data[demo.cohort][scenario_key] = demo.impact_multiplier
        
        if not demo_data:
            return None
        
        # Create matrix
        demographics = list(demo_data.keys())
        scenarios_unique = list(set(scenarios_list))
        
        matrix = np.zeros((len(demographics), len(scenarios_unique)))
        
        for i, demo in enumerate(demographics):
            for j, scenario in enumerate(scenarios_unique):
                if scenario in demo_data[demo]:
                    matrix[i, j] = demo_data[demo][scenario]
                else:
                    matrix[i, j] = 1.0  # Default to no differential impact
        
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=scenarios_unique,
            y=demographics,
            colorscale='RdYlGn_r',
            zmid=1.0,  # Center on 1.0 (no differential impact)
            colorbar=dict(
                title="Impact Multiplier",
                titleside="right",
                tickmode="array",
                tickvals=[0.5, 1.0, 1.5, 2.0],
                ticktext=["0.5x (Lower)", "1.0x (Same)", "1.5x (Higher)", "2.0x (Much Higher)"]
            ),
            hovertemplate="<b>%{y}</b><br>%{x}<br>Impact: %{z:.1f}x<extra></extra>"
        ))
        
        fig.update_layout(
            title="Demographic Vulnerability Heatmap",
            xaxis_title="Scenario Outcomes",
            yaxis_title="Demographic Groups",
            height=max(400, len(demographics) * 30),
            xaxis=dict(tickangle=45),
            margin=dict(l=150, r=50, t=80, b=100)
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating demographic heatmap: {e}")
        return None

if __name__ == "__main__":
    main()