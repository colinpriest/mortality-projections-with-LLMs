"""
Launch script for the Enhanced Mortality Projection Dashboard
Features instructor library with Pydantic-validated structured LLM responses
"""

import subprocess
import sys
import os

def check_env_file():
    """Check if .env file exists and has API key"""
    if not os.path.exists('.env'):
        print("❌ .env file not found!")
        print("📋 Please copy .env.example to .env and add your OpenAI API key")
        return False
    
    with open('.env', 'r') as f:
        content = f.read()
        if 'your_openai_api_key_here' in content:
            print("⚠️  Please update your OpenAI API key in the .env file")
            print("🔑 Get your API key from: https://platform.openai.com/api-keys")
            return False
    
    print("✅ .env file configured")
    return True

def main():
    # Set UTF-8 encoding for output
    import sys
    import io
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("Enhanced LLM-Powered Mortality Dashboard")
    print("Featuring Instructor + Pydantic Structured Responses")
    print("=" * 55)
    
    # Check environment
    if not check_env_file():
        print("\\nSetup Instructions:")
        print("1. Copy .env.example to .env")
        print("2. Get OpenAI API key from https://platform.openai.com/api-keys")
        print("3. Replace 'your_openai_api_key_here' with your actual key")
        print("4. Run this script again")
        return
    
    # Check if all packages are installed
    try:
        import streamlit
        import plotly
        import openai
        import instructor
        import pydantic
        from dotenv import load_dotenv
        print("All required packages installed")
    except ImportError as e:
        print(f"Missing package: {e}")
        print("Run: pip install -r requirements.txt")
        return
    
    print("\\nEnhanced Features:")
    print("🔒 Pydantic-validated LLM responses")
    print("📊 Structured data extraction")
    print("🎯 Type-safe AI analysis")
    print("⚡ Instructor library integration")
    print("🧬 Professional mortality insights")
    
    print("\\nLaunching enhanced dashboard...")
    print("Dashboard will open in your browser")
    print("Press Ctrl+C to stop")
    
    # Launch Streamlit with enhanced dashboard
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", 
        "enhanced_dashboard.py",
        "--server.port=8501",
        "--server.address=localhost"
    ])

if __name__ == "__main__":
    main()