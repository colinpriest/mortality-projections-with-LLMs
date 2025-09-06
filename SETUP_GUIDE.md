# 🚀 Setup Guide for LLM-Enhanced Mortality Dashboard

## Prerequisites
- Python 3.8 or higher
- OpenAI API account and key

## Step-by-Step Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` - Web dashboard framework
- `openai` - GPT-4o API integration  
- `plotly` - Interactive visualizations
- `pandas`, `numpy` - Data processing
- `python-dotenv` - Environment management
- Plus statistical/ML libraries

### 2. Configure OpenAI API

#### Get Your API Key:
1. Visit [OpenAI Platform](https://platform.openai.com/api-keys)
2. Create account or sign in
3. Generate new API key
4. **Copy the key immediately** (you won't see it again)

#### Configure Environment:
```bash
# Copy the template
cp .env.example .env

# Edit .env file and replace:
OPENAI_API_KEY=your_openai_api_key_here
# with your actual key:
OPENAI_API_KEY=sk-proj-abcd1234...
```

#### Optional Settings:
```bash
# Use cheaper model (default is gpt-4o)
OPENAI_MODEL=gpt-4o-mini

# Add HMD credentials if you have them
HMD_USERNAME=your_username
HMD_PASSWORD=your_password
```

### 3. Launch Dashboard

#### Option A: Use Launch Script (Recommended)
```bash
python run_dashboard.py
```

#### Option B: Direct Streamlit
```bash
streamlit run mortality_dashboard.py
```

### 4. Access Dashboard
- Dashboard opens at: `http://localhost:8501`
- If it doesn't open automatically, click the link in terminal
- Use Ctrl+C to stop the server

## 🔍 Troubleshooting

### Common Issues:

#### "No OpenAI API key found"
- Check `.env` file exists in the same directory
- Verify API key is correctly pasted (no extra spaces)
- Ensure key starts with `sk-` 

#### "Module not found" errors
```bash
pip install -r requirements.txt --upgrade
```

#### Dashboard won't load
- Check if port 8501 is available
- Try: `streamlit run mortality_dashboard.py --server.port=8502`

#### Unicode/encoding errors on Windows
- The system handles this automatically
- If issues persist, use UTF-8 capable terminal

### API Costs:
- **GPT-4o**: ~$0.10-0.50 per dashboard session
- **GPT-4o-mini**: ~$0.01-0.05 per dashboard session  
- Analysis calls are optimized to minimize costs

## 📊 What You'll See

### Dashboard Tabs:
1. **Data Overview** - Life expectancy trends, cause of death analysis
2. **Mortality Surface** - 3D visualization of mortality by age/year
3. **Projections** - 30-year forecasts with confidence intervals
4. **Uncertainty Analysis** - Decomposition of prediction uncertainties  
5. **Scenario Analysis** - Future risk scenarios and impacts
6. **Model Validation** - Backtesting results and performance

### AI Features:
- GPT-4o provides expert commentary on each visualization
- Real-time analysis of mortality patterns and trends
- Strategic insights for actuarial and policy applications
- Professional explanations suitable for different audiences

## 🎓 Educational Use

### For Students:
- Modify model parameters and observe impacts
- Test different scenarios and interpret results
- Compare traditional vs AI-enhanced approaches
- Practice communicating uncertainty to stakeholders

### For Instructors:
- All code is fully documented and educational
- Modular design allows focus on specific components
- Real data provides authentic actuarial experience
- AI integration demonstrates cutting-edge techniques

## 🔧 Customization

### Change Models:
Edit `mortality_projection_system.py` to modify:
- Lee-Carter parameters
- Ensemble model weights  
- Projection horizons
- Uncertainty components

### Modify AI Analysis:
Edit `mortality_dashboard.py` to customize:
- GPT-4o prompts and analysis
- Visualization commentary
- Audience-specific explanations

### Add Data Sources:
Extend `RealDataDownloader` class to include:
- Additional countries
- More recent data
- Alternative mortality databases
- Custom data sources

Ready to explore AI-enhanced actuarial modeling! 🚀