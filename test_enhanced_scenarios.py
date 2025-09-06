#!/usr/bin/env python3
"""
Test script for enhanced scenario generation with multiple severity outcomes
"""

import os
from mortality_projection_system import LLMAnalyzer

def test_enhanced_scenarios():
    """Test the enhanced scenario generation"""
    print("Testing Enhanced Scenario Generation")
    print("=" * 60)
    
    # Initialize LLM analyzer 
    analyzer = LLMAnalyzer()
    
    # Test context
    context = {
        "current_year": 2025,
        "base_life_expectancy": 79.0
    }
    
    try:
        print("Generating enhanced scenarios...")
        scenarios = analyzer.generate_enhanced_mortality_scenarios(context)
        
        print(f"Successfully generated {len(scenarios.scenarios)} scenarios")
        
        # Display results
        for i, scenario in enumerate(scenarios.scenarios, 1):
            print(f"\nScenario {i}: {scenario.name}")
            print(f"   Description: {scenario.description[:100]}...")
            print(f"   Time horizon: {scenario.time_horizon}")
            print(f"   Geographic scope: {scenario.geographic_scope}")
            
            print(f"   Severity outcomes: {len(scenario.severity_outcomes)}")
            for outcome in scenario.severity_outcomes:
                print(f"     - {outcome.severity}: {outcome.probability:.1%} probability, {outcome.impact_magnitude:+.1%} impact")
                print(f"       {len(outcome.demographic_impacts)} demographic impacts")
                
                # Show first demographic impact as example
                if outcome.demographic_impacts:
                    demo = outcome.demographic_impacts[0]
                    print(f"       Example: {demo.cohort} (multiplier: {demo.impact_multiplier:.1f}x)")
        
        print(f"\nAnalysis Overview: {scenarios.analysis_overview}")
        print(f"Critical scenarios: {', '.join(scenarios.critical_scenarios)}")
        
        print("\nEnhanced scenario generation test completed successfully!")
        return True
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_enhanced_scenarios()
    exit(0 if success else 1)