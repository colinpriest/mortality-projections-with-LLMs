"""
LLM-Enhanced Mortality Projection Dashboard
A comprehensive Streamlit dashboard with GPT-4o powered analysis and commentary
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
import json
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our mortality projection system
from mortality_projection_system import (
    RealDataDownloader, 
    LeeCaterModel, 
    MortalityEnsemble,
    ModelValidator,
    MortalityData,
    ProjectionResults
)

# Load environment variables
load_dotenv()

class EnhancedLLMAnalyzer:
    """Enhanced LLM Analyzer with GPT-4o and real API integration"""
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o")
        
        if not self.api_key or self.api_key == "your_openai_api_key_here":
            st.error("⚠️ OpenAI API key not found! Please add your API key to the .env file")
            st.info("1. Copy .env.example to .env\\n2. Add your OpenAI API key\\n3. Restart the dashboard")
            st.stop()
        
        # Initialize OpenAI client
        openai.api_key = self.api_key
        
    def get_gpt_response(self, messages, temperature=0.3):
        """Get response from GPT-4o"""
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"LLM Analysis Error: {str(e)}"
    
    def analyze_mortality_surface(self, mortality_data: MortalityData) -> str:
        """Analyze mortality surface patterns"""
        
        # Calculate key statistics
        recent_rates = mortality_data.rates.iloc[:, -5:].mean(axis=1)
        historical_rates = mortality_data.rates.iloc[:, :5].mean(axis=1)
        improvement = (historical_rates - recent_rates) / historical_rates * 100
        
        peak_mortality_ages = recent_rates.idxmax()
        min_mortality_age = recent_rates.iloc[5:20].idxmin()  # Exclude infants
        
        messages = [
            {"role": "system", "content": "You are an expert actuarial scientist analyzing mortality data. Provide insights that would be valuable for actuaries, policymakers, and researchers."},
            {"role": "user", "content": f"""
            Analyze this US mortality surface data (1999-2021):
            
            Key Statistics:
            - Age with lowest mortality (5-20): {min_mortality_age}
            - Recent infant mortality: {recent_rates[0]:.4f}
            - Recent elderly mortality (age 80): {recent_rates[80]:.4f}
            - Average mortality improvement: {improvement.mean():.1f}%
            - Best improvement age: {improvement.idxmax()} ({improvement.max():.1f}%)
            - Worst improvement age: {improvement.idxmin()} ({improvement.min():.1f}%)
            
            Provide 3-4 key insights about:
            1. Age-specific mortality patterns
            2. Temporal trends and improvements
            3. Actuarial implications
            4. Any concerning patterns
            
            Keep response concise and professional.
            """}
        ]
        
        return self.get_gpt_response(messages)
    
    def analyze_projections(self, results: ProjectionResults, mortality_data: MortalityData) -> str:
        """Analyze mortality projections"""
        
        le_central = results.life_expectancy['central']
        le_lower = results.life_expectancy['lower'] 
        le_upper = results.life_expectancy['upper']
        uncertainty = results.life_expectancy['std']
        
        # Current US life expectancy (from data)
        current_le = 78.9  # Approximate current US LE
        improvement = le_central - current_le
        
        messages = [
            {"role": "system", "content": "You are an expert actuary analyzing life expectancy projections. Focus on practical implications for insurance, pensions, and healthcare planning."},
            {"role": "user", "content": f"""
            Analyze these US mortality projections:
            
            Projections:
            - Central life expectancy: {le_central:.1f} years
            - 95% Confidence interval: [{le_lower:.1f}, {le_upper:.1f}]
            - Uncertainty (std dev): {uncertainty:.1f} years
            - Improvement vs current: {improvement:.1f} years
            
            Model weights:
            - Lee-Carter: {results.model_weights.get('lee_carter', 0):.0%}
            - CBD: {results.model_weights.get('cbd', 0):.0%}
            - Machine Learning: {results.model_weights.get('ml', 0):.0%}
            - LLM-adjusted: {results.model_weights.get('llm_adjusted', 0):.0%}
            
            Top scenarios:
            {[s['name'] + f" (p={s['probability']:.1f}, impact={s['impact']:.0%})" for s in results.scenarios[:3]]}
            
            Provide analysis on:
            1. Reasonableness of projections
            2. Key risk factors and uncertainties
            3. Implications for actuarial planning
            4. Model reliability assessment
            
            Be concise but comprehensive.
            """}
        ]
        
        return self.get_gpt_response(messages)
    
    def analyze_uncertainty_components(self, results: ProjectionResults) -> str:
        """Analyze uncertainty decomposition"""
        
        param_unc = np.mean(results.uncertainty_components['parameter'])
        model_unc = np.mean(results.uncertainty_components['model'])
        scenario_unc = np.mean(results.uncertainty_components['scenario'])
        total_unc = np.mean(results.uncertainty_components['total'])
        
        messages = [
            {"role": "system", "content": "You are a risk management expert analyzing uncertainty in mortality projections. Focus on practical risk management implications."},
            {"role": "user", "content": f"""
            Analyze this uncertainty decomposition for mortality projections:
            
            Uncertainty Components (as standard deviations):
            - Parameter uncertainty: {param_unc:.3f}
            - Model uncertainty: {model_unc:.3f}
            - Scenario uncertainty: {scenario_unc:.3f}
            - Total uncertainty: {total_unc:.3f}
            
            Parameter % of total: {(param_unc/total_unc)*100:.1f}%
            Model % of total: {(model_unc/total_unc)*100:.1f}%
            Scenario % of total: {(scenario_unc/total_unc)*100:.1f}%
            
            Provide insights on:
            1. Which uncertainty source dominates and why
            2. Risk management implications
            3. How to reduce key uncertainties
            4. What this means for decision-making
            
            Be practical and actionable.
            """}
        ]
        
        return self.get_gpt_response(messages)
    
    def analyze_scenarios(self, scenarios: list) -> str:
        """Analyze scenario impacts"""
        
        # Sort scenarios by impact magnitude
        sorted_scenarios = sorted(scenarios, key=lambda x: abs(x['impact']), reverse=True)
        
        messages = [
            {"role": "system", "content": "You are a strategic risk analyst evaluating future mortality scenarios. Focus on strategic planning implications."},
            {"role": "user", "content": f"""
            Analyze these mortality scenarios for the next 10-30 years:
            
            Scenarios (sorted by impact):
            {json.dumps([{
                'name': s['name'], 
                'description': s['description'],
                'probability': s['probability'],
                'impact': f"{s['impact']:.0%}",
                'age_groups': s['age_groups'][:5]  # First 5 age groups
            } for s in sorted_scenarios], indent=2)}
            
            Provide analysis on:
            1. Most critical scenarios to monitor
            2. Strategic implications for different sectors
            3. Early warning indicators to watch
            4. Risk mitigation strategies
            
            Focus on actionable insights.
            """}
        ]
        
        return self.get_gpt_response(messages)
    
    def analyze_validation_results(self, metrics: dict) -> str:
        """Analyze model validation results"""
        
        messages = [
            {"role": "system", "content": "You are a model validation expert assessing mortality projection models. Focus on model reliability and limitations."},
            {"role": "user", "content": f"""
            Analyze these model validation results:
            
            Backtest Metrics (5-year holdout):
            - Mean Absolute Error: {metrics['mae']:.6f}
            - Root Mean Squared Error: {metrics['rmse']:.6f}
            - Mean Absolute Percentage Error: {metrics['mape']:.1f}%
            - 95% Coverage: {metrics['coverage_95']:.1%}
            - Average interval width: {metrics['interval_width']:.6f}
            
            Provide assessment of:
            1. Model accuracy and reliability
            2. Coverage adequacy (should be ~95%)
            3. Areas of concern or strength
            4. Recommendations for model use
            
            Be specific about what these metrics mean for practical use.
            """}
        ]
        
        return self.get_gpt_response(messages)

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

def create_mortality_surface_plot(mortality_data: MortalityData):
    """Create 3D mortality surface plot"""
    
    fig = go.Figure(data=[go.Surface(
        z=np.log(mortality_data.rates.values + 1e-10),
        x=mortality_data.years,
        y=mortality_data.ages,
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

def create_projection_fan_chart(results: ProjectionResults):
    """Create fan chart showing projection uncertainty"""
    
    fig = go.Figure()
    
    # Project years
    current_year = 2022
    years = np.arange(current_year, current_year + 30)
    
    # Select age 40 for demonstration
    age_idx = 40
    
    if results.upper_bound.shape[1] >= len(years):
        upper = results.upper_bound.iloc[age_idx, :len(years)]
        lower = results.lower_bound.iloc[age_idx, :len(years)]
        central = results.central_projection.iloc[age_idx, :len(years)]
    else:
        # Truncate years to match data
        years = years[:results.upper_bound.shape[1]]
        upper = results.upper_bound.iloc[age_idx, :]
        lower = results.lower_bound.iloc[age_idx, :]
        central = results.central_projection.iloc[age_idx, :]
    
    # 95% CI
    fig.add_trace(go.Scatter(
        x=years,
        y=upper,
        fill=None,
        mode='lines',
        line_color='rgba(0,100,80,0)',
        showlegend=False
    ))
    
    fig.add_trace(go.Scatter(
        x=years,
        y=lower,
        fill='tonexty',
        mode='lines',
        line_color='rgba(0,100,80,0)',
        name='95% Confidence Interval'
    ))
    
    # Central projection
    fig.add_trace(go.Scatter(
        x=years,
        y=central,
        mode='lines',
        line=dict(color='rgb(0,100,80)', width=3),
        name='Central Projection'
    ))
    
    fig.update_layout(
        title=f'Mortality Rate Projection for Age {age_idx}',
        xaxis_title='Year',
        yaxis_title='Mortality Rate',
        hovermode='x unified',
        width=800,
        height=500
    )
    
    return fig

def create_uncertainty_waterfall(results: ProjectionResults):
    """Create waterfall chart of uncertainty components"""
    
    components = results.uncertainty_components
    
    fig = go.Figure(go.Waterfall(
        name="Uncertainty Sources",
        orientation="v",
        measure=["relative", "relative", "relative", "total"],
        x=["Parameter\\nUncertainty", "Model\\nUncertainty", "Scenario\\nUncertainty", "Total\\nUncertainty"],
        y=[
            np.mean(components['parameter']),
            np.mean(components['model']),
            np.mean(components['scenario']),
            np.mean(components['total'])
        ],
        text=[
            f"{np.mean(components['parameter']):.3f}",
            f"{np.mean(components['model']):.3f}",
            f"{np.mean(components['scenario']):.3f}",
            f"{np.mean(components['total']):.3f}"
        ],
        textposition="outside",
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        increasing={"marker": {"color": "red"}},
        decreasing={"marker": {"color": "green"}},
        totals={"marker": {"color": "blue"}}
    ))
    
    fig.update_layout(
        title="Uncertainty Decomposition in Mortality Projections",
        yaxis_title="Uncertainty (Standard Deviation)",
        showlegend=False,
        width=800,
        height=500
    )
    
    return fig

def create_scenario_tornado(scenarios: list):
    """Create tornado diagram of scenario impacts"""
    
    scenarios_sorted = sorted(scenarios, key=lambda x: abs(x['impact']), reverse=True)
    
    fig = go.Figure()
    
    for scenario in scenarios_sorted:
        impact = scenario['impact'] * 100
        prob = scenario['probability']
        
        fig.add_trace(go.Bar(
            name=scenario['name'],
            x=[impact],
            y=[scenario['name']],
            orientation='h',
            marker=dict(
                color='red' if impact > 0 else 'green',
                opacity=min(prob * 2, 1.0)  # Scale opacity with probability
            ),
            text=f"{impact:+.1f}% (p={prob:.2f})",
            textposition='outside',
            showlegend=False
        ))
    
    fig.update_layout(
        title='Scenario Impact Analysis (Next 10-30 Years)',
        xaxis_title='Impact on Mortality (%)',
        yaxis_title='Scenario',
        xaxis=dict(range=[-30, 30]),
        width=800,
        height=500
    )
    
    return fig

def create_life_expectancy_comparison():
    """Create life expectancy comparison chart"""
    
    # Real life expectancy data
    years = list(range(1999, 2022))
    us_le = [76.7, 76.8, 76.9, 76.9, 77.0, 77.5, 77.5, 77.7, 77.9, 78.0,
             78.4, 78.5, 78.6, 78.7, 78.7, 78.8, 78.7, 78.7, 78.6, 78.7,
             78.9, 77.0, 76.4]  # Including COVID impact
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=years,
        y=us_le,
        mode='lines+markers',
        name='Historical US Life Expectancy',
        line=dict(color='blue', width=3),
        marker=dict(size=6)
    ))
    
    # Add annotation for COVID impact
    fig.add_annotation(
        x=2020, y=77.0,
        text="COVID-19 Impact",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor="red"
    )
    
    fig.update_layout(
        title='US Life Expectancy Trends (1999-2021)',
        xaxis_title='Year',
        yaxis_title='Life Expectancy (Years)',
        width=800,
        height=500,
        hovermode='x unified'
    )
    
    return fig

def create_cause_of_death_chart(cdc_data):
    """Create cause of death analysis chart"""
    
    # Get recent data
    recent_data = cdc_data[cdc_data['year'] >= 2019].copy()
    
    # Group by cause and sum deaths
    cause_deaths = recent_data.groupby('cause')['deaths'].sum().sort_values(ascending=True).tail(10)
    
    fig = go.Figure(go.Bar(
        x=cause_deaths.values,
        y=cause_deaths.index,
        orientation='h',
        marker_color='steelblue'
    ))
    
    fig.update_layout(
        title='Leading Causes of Death in US (2019-2021)',
        xaxis_title='Total Deaths',
        yaxis_title='Cause of Death',
        width=800,
        height=500
    )
    
    return fig

def main():
    """Main Streamlit application"""
    
    st.set_page_config(
        page_title="LLM-Enhanced Mortality Projection System",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("🧬 LLM-Enhanced Mortality Risk Analysis Dashboard")
    st.markdown("*Integrating Traditional Actuarial Models with GPT-4o AI Analysis*")
    
    # Initialize LLM analyzer
    llm = EnhancedLLMAnalyzer()
    
    # Load data
    try:
        mortality_data, cdc_data, ssa_tables = load_mortality_data()
        st.success(f"✅ Data loaded: {len(mortality_data.ages)} ages, {len(mortality_data.years)} years, {len(cdc_data)} CDC records")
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
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Data Overview", 
        "🎯 Mortality Surface", 
        "🔮 Projections", 
        "⚖️ Uncertainty Analysis", 
        "🎲 Scenario Analysis", 
        "✅ Model Validation"
    ])
    
    with tab1:
        st.header("Data Overview & Life Expectancy Trends")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Life expectancy trend chart
            le_fig = create_life_expectancy_comparison()
            st.plotly_chart(le_fig, use_container_width=True)
            
            # Cause of death chart
            cod_fig = create_cause_of_death_chart(cdc_data)
            st.plotly_chart(cod_fig, use_container_width=True)
        
        with col2:
            st.subheader("📊 Data Summary")
            st.metric("Years of Data", f"{mortality_data.years[0]}-{mortality_data.years[-1]}")
            st.metric("Age Range", f"{mortality_data.ages[0]}-{mortality_data.ages[-1]}")
            st.metric("Countries", mortality_data.country)
            st.metric("CDC Records", f"{len(cdc_data):,}")
            
            st.subheader("🎯 Key Statistics")
            current_infant_mort = mortality_data.rates.iloc[0, -1]
            current_elderly_mort = mortality_data.rates.iloc[80, -1]
            st.metric("Infant Mortality", f"{current_infant_mort:.4f}")
            st.metric("Age 80 Mortality", f"{current_elderly_mort:.3f}")
            
            st.subheader("🤖 GPT-4o Data Analysis")
            with st.spinner("Analyzing data patterns..."):
                data_analysis = llm.analyze_mortality_surface(mortality_data)
                st.info(data_analysis)
    
    with tab2:
        st.header("3D Mortality Surface Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Mortality surface plot
            surface_fig = create_mortality_surface_plot(mortality_data)
            st.plotly_chart(surface_fig, use_container_width=True)
        
        with col2:
            st.subheader("🤖 GPT-4o Surface Analysis")
            with st.spinner("Analyzing mortality surface patterns..."):
                surface_analysis = llm.analyze_mortality_surface(mortality_data)
                st.info(surface_analysis)
            
            st.subheader("📋 Surface Insights")
            st.write("**Age Patterns:**")
            st.write("- Lowest: Ages 5-15 (accident hump)")
            st.write("- Peak infant mortality at birth")
            st.write("- Exponential increase after 65")
            
            st.write("**Time Trends:**")
            st.write("- General mortality improvement")
            st.write("- COVID impact in 2020-2021")
            st.write("- Plateauing improvements recently")
    
    with tab3:
        st.header("Mortality Projections & Life Expectancy")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Fan chart
            fan_fig = create_projection_fan_chart(results)
            st.plotly_chart(fan_fig, use_container_width=True)
        
        with col2:
            st.subheader("🎯 Projection Results")
            st.metric(
                "Central Life Expectancy", 
                f"{results.life_expectancy['central']:.1f} years",
                delta=f"{results.life_expectancy['central'] - 78.9:.1f}"
            )
            st.metric(
                "95% Confidence Interval", 
                f"[{results.life_expectancy['lower']:.1f}, {results.life_expectancy['upper']:.1f}]"
            )
            st.metric("Uncertainty (σ)", f"{results.life_expectancy['std']:.1f} years")
            
            st.subheader("⚖️ Model Weights")
            for model, weight in results.model_weights.items():
                st.progress(weight, text=f"{model.replace('_', ' ').title()}: {weight:.0%}")
        
        st.subheader("🤖 GPT-4o Projection Analysis")
        with st.spinner("Analyzing mortality projections..."):
            projection_analysis = llm.analyze_projections(results, mortality_data)
            st.success(projection_analysis)
    
    with tab4:
        st.header("Uncertainty Decomposition Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Uncertainty waterfall
            uncertainty_fig = create_uncertainty_waterfall(results)
            st.plotly_chart(uncertainty_fig, use_container_width=True)
        
        with col2:
            st.subheader("📊 Uncertainty Breakdown")
            components = results.uncertainty_components
            
            param_unc = np.mean(components['parameter'])
            model_unc = np.mean(components['model'])
            scenario_unc = np.mean(components['scenario'])
            total_unc = np.mean(components['total'])
            
            st.metric("Parameter Uncertainty", f"{param_unc:.3f}")
            st.metric("Model Uncertainty", f"{model_unc:.3f}")
            st.metric("Scenario Uncertainty", f"{scenario_unc:.3f}")
            st.metric("Total Uncertainty", f"{total_unc:.3f}")
            
            # Percentage breakdown
            st.subheader("📈 Relative Contributions")
            st.write(f"Parameter: {(param_unc/total_unc)*100:.1f}%")
            st.write(f"Model: {(model_unc/total_unc)*100:.1f}%")
            st.write(f"Scenario: {(scenario_unc/total_unc)*100:.1f}%")
        
        st.subheader("🤖 GPT-4o Uncertainty Analysis")
        with st.spinner("Analyzing uncertainty components..."):
            uncertainty_analysis = llm.analyze_uncertainty_components(results)
            st.warning(uncertainty_analysis)
    
    with tab5:
        st.header("Future Scenario Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Scenario tornado chart
            scenario_fig = create_scenario_tornado(results.scenarios)
            st.plotly_chart(scenario_fig, use_container_width=True)
        
        with col2:
            st.subheader("🎲 Top Scenarios")
            sorted_scenarios = sorted(results.scenarios, key=lambda x: abs(x['impact']), reverse=True)
            
            for i, scenario in enumerate(sorted_scenarios[:3]):
                with st.expander(f"{i+1}. {scenario['name']}"):
                    st.write(f"**Description:** {scenario['description']}")
                    st.write(f"**Probability:** {scenario['probability']:.1%}")
                    st.write(f"**Impact:** {scenario['impact']:+.0%}")
                    st.write(f"**Age Groups:** {scenario['age_groups'][:5]}")
        
        st.subheader("🤖 GPT-4o Scenario Analysis")
        with st.spinner("Analyzing future scenarios..."):
            scenario_analysis = llm.analyze_scenarios(results.scenarios)
            st.error(scenario_analysis)
    
    with tab6:
        st.header("Model Validation & Performance")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📊 Validation Metrics")
            
            # Display metrics in a nice format
            metrics_df = pd.DataFrame({
                'Metric': ['Mean Absolute Error', 'Root Mean Squared Error', 'Mean Absolute Percentage Error', 
                          '95% Coverage Rate', 'Average Interval Width'],
                'Value': [
                    f"{validation_metrics['mae']:.6f}",
                    f"{validation_metrics['rmse']:.6f}",
                    f"{validation_metrics['mape']:.1f}%",
                    f"{validation_metrics['coverage_95']:.1%}",
                    f"{validation_metrics['interval_width']:.6f}"
                ]
            })
            
            st.dataframe(metrics_df, use_container_width=True)
            
            # Coverage assessment
            coverage = validation_metrics['coverage_95']
            if coverage >= 0.90 and coverage <= 0.98:
                st.success(f"✅ Good coverage: {coverage:.1%}")
            elif coverage < 0.90:
                st.warning(f"⚠️ Under-coverage: {coverage:.1%}")
            else:
                st.error(f"❌ Over-coverage: {coverage:.1%}")
        
        with col2:
            st.subheader("🎯 Model Performance")
            
            # Performance indicators
            mae_score = "Good" if validation_metrics['mae'] < 0.01 else "Needs Improvement"
            rmse_score = "Good" if validation_metrics['rmse'] < 0.02 else "Needs Improvement"
            
            st.write(f"**MAE Assessment:** {mae_score}")
            st.write(f"**RMSE Assessment:** {rmse_score}")
            
            st.subheader("📈 Model Weights")
            weights_df = pd.DataFrame({
                'Model': list(results.model_weights.keys()),
                'Weight': list(results.model_weights.values())
            })
            st.bar_chart(weights_df.set_index('Model'))
        
        st.subheader("🤖 GPT-4o Validation Analysis")
        with st.spinner("Analyzing model validation results..."):
            validation_analysis = llm.analyze_validation_results(validation_metrics)
            st.info(validation_analysis)
    
    # Footer
    st.markdown("---")
    st.markdown("*🤖 Powered by GPT-4o | 📊 Real data from CDC, SSA, WHO, HMD | 🧬 Advanced actuarial modeling*")

if __name__ == "__main__":
    main()