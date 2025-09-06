#!/usr/bin/env python3
"""
Debug script to investigate missing points in Enhanced Scenario Risk Map
"""

from mortality_projection_system import LLMAnalyzer

def debug_enhanced_scenarios():
    """Debug the enhanced scenario visualization"""
    print("Debug: Enhanced Scenario Risk Map")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = LLMAnalyzer()
    
    # Generate enhanced scenarios
    enhanced_scenarios = analyzer.generate_enhanced_mortality_scenarios({})
    
    if not hasattr(enhanced_scenarios, 'scenarios'):
        print("ERROR: No scenarios found")
        return
    
    print(f"Total scenarios: {len(enhanced_scenarios.scenarios)}")
    
    all_points = []
    coordinates_count = {}
    
    for i, scenario in enumerate(enhanced_scenarios.scenarios):
        print(f"\nScenario {i+1}: {scenario.name}")
        print(f"  Severity outcomes: {len(scenario.severity_outcomes)}")
        
        for j, outcome in enumerate(scenario.severity_outcomes):
            x_coord = outcome.impact_magnitude * 100
            y_coord = outcome.probability * 100
            coord_key = f"({x_coord:.1f}, {y_coord:.1f})"
            
            if coord_key in coordinates_count:
                coordinates_count[coord_key] += 1
                print(f"  WARNING: DUPLICATE COORDINATES: {outcome.severity} at {coord_key}")
            else:
                coordinates_count[coord_key] = 1
            
            point_info = {
                'scenario': scenario.name,
                'severity': outcome.severity,
                'x': x_coord,
                'y': y_coord,
                'legend_name': f"{scenario.name} - {outcome.severity}"
            }
            all_points.append(point_info)
            
            print(f"    {j+1}. {outcome.severity}: prob={outcome.probability:.1%}, impact={outcome.impact_magnitude:+.1%} -> ({x_coord:.1f}, {y_coord:.1f})")
    
    print(f"\nSummary:")
    print(f"Total data points expected: {len(all_points)}")
    print(f"Unique coordinates: {len(coordinates_count)}")
    print(f"Overlapping points: {len(all_points) - len(coordinates_count)}")
    
    if coordinates_count:
        print(f"\nCoordinate frequency:")
        for coord, count in coordinates_count.items():
            if count > 1:
                print(f"  {coord}: {count} points (OVERLAPPING)")
                # Show which points overlap
                overlapping = [p for p in all_points if f"({p['x']:.1f}, {p['y']:.1f})" == coord]
                for p in overlapping:
                    print(f"    - {p['legend_name']}")
    
    print(f"\nLegend entries (should be {len(all_points)}):")
    for i, point in enumerate(all_points):
        print(f"  {i+1}. {point['legend_name']}")

if __name__ == "__main__":
    debug_enhanced_scenarios()