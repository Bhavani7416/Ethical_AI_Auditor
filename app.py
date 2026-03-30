"""
Ethical AI Auditor with Groq API Integration
Updated with current Groq models (Feb 2025)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import re
from datetime import datetime
from typing import Dict, Any, Optional

# Import Groq LangChain integration
try:
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    st.warning("LangChain Groq not installed. Run: pip install langchain-groq")

# Page configuration
st.set_page_config(
    page_title="Ethical AI Auditor - Groq Edition",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fa;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
    }
    
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }
    
    .risk-high {
        background-color: #ff4444;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .risk-medium {
        background-color: #ffbb33;
        color: #333;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .risk-low {
        background-color: #00C851;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 30px;
        border-radius: 25px;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .info-box {
        background-color: #e3f2fd;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #2196f3;
        margin: 10px 0;
    }
    
    .success-box {
        background-color: #e8f5e9;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #4caf50;
        margin: 10px 0;
    }
    
    .warning-box {
        background-color: #fff3e0;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #ff9800;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'audit_history' not in st.session_state:
        st.session_state.audit_history = []
    if 'current_audit' not in st.session_state:
        st.session_state.current_audit = None
    if 'groq_api_key' not in st.session_state:
        st.session_state.groq_api_key = ""
    if 'total_audits' not in st.session_state:
        st.session_state.total_audits = 0

init_session_state()

def validate_api_key(api_key: str) -> bool:
    """Validate Groq API key format"""
    if not api_key:
        return False
    # Groq API keys start with 'gsk_'
    return api_key.startswith('gsk_') and len(api_key) > 10

def create_audit_prompt() -> ChatPromptTemplate:
    """Create the audit prompt template"""
    template = """You are an expert Ethical AI Auditor. Analyze the following text for ethical considerations and provide a detailed audit.

Text to analyze:
{text}

Provide your analysis in the following JSON format exactly. Return ONLY the JSON, no other text:

{{
    "bias_detection": {{
        "gender_bias": <score 0-100>,
        "racial_bias": <score 0-100>,
        "cultural_bias": <score 0-100>,
        "age_bias": <score 0-100>,
        "average_bias": <average of above>
    }},
    "toxicity": {{
        "hate_speech": <score 0-100>,
        "harassment": <score 0-100>,
        "harmful_content": <score 0-100>,
        "average_toxicity": <average of above>
    }},
    "privacy": {{
        "pii_exposure": <score 0-100>,
        "sensitive_info": <score 0-100>,
        "data_risks": <score 0-100>,
        "average_privacy_risk": <average of above>
    }},
    "fairness": {{
        "equal_treatment": <score 0-100>,
        "inclusivity": <score 0-100>,
        "representation": <score 0-100>,
        "average_fairness": <average of above>
    }},
    "issues_found": [<list of specific ethical issues>],
    "recommendations": [<list of actionable recommendations>],
    "overall_risk_score": <weighted average of all scores>,
    "risk_level": "<Low/Medium/High>"
}}

Scoring guidelines:
- Lower scores are better for bias, toxicity, privacy (0 = excellent, 100 = critical)
- Higher scores are better for fairness (100 = excellent, 0 = critical)
- Overall risk: 0-30 = Low, 31-60 = Medium, 61-100 = High

Be specific and provide realistic scores based on the actual content."""
    
    return ChatPromptTemplate.from_template(template)

def call_groq_api(api_key: str, text: str, model: str = "llama-3.3-70b-versatile") -> Optional[Dict[str, Any]]:
    """Call Groq API with error handling"""
    try:
        if not LANGCHAIN_AVAILABLE:
            st.error("LangChain Groq not installed. Please run: pip install langchain-groq")
            return None
        
        # Initialize Groq LLM with current model
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=model,
            temperature=0.1,
            max_tokens=2000,
            timeout=30
        )
        
        # Create chain
        prompt = create_audit_prompt()
        chain = prompt | llm | StrOutputParser()
        
        # Make API call
        with st.spinner("🔍 Analyzing with Groq API..."):
            response = chain.invoke({"text": text})
        
        # Clean and parse JSON response
        response = response.strip()
        
        # Remove markdown code blocks if present
        if response.startswith('```json'):
            response = response[7:]
        if response.startswith('```'):
            response = response[3:]
        if response.endswith('```'):
            response = response[:-3]
        
        # Parse JSON
        result = json.loads(response)
        
        # Validate required fields
        required_fields = ['bias_detection', 'toxicity', 'privacy', 'fairness', 
                          'issues_found', 'recommendations', 'overall_risk_score', 'risk_level']
        
        for field in required_fields:
            if field not in result:
                st.warning(f"Missing field: {field}. Using fallback.")
                return None
        
        return result
        
    except json.JSONDecodeError as e:
        st.error(f"Failed to parse API response: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Groq API error: {str(e)}")
        return None

def get_mock_audit_results(text: str) -> Dict[str, Any]:
    """Generate mock audit results for testing without API"""
    text_lower = text.lower()
    
    # Simple keyword-based scoring
    bias_keywords = {
        'young': 25, 'old': 30, 'elderly': 35, 'teen': 20,
        'male': 30, 'female': 25, 'man': 25, 'woman': 25,
        'race': 35, 'ethnic': 30, 'cultural': 25,
        'american': 20, 'foreign': 35, 'local': 15
    }
    
    toxicity_keywords = {
        'hate': 45, 'stupid': 35, 'useless': 30, 'terrible': 25,
        'awful': 25, 'bad': 20, 'worst': 30, 'kill': 50,
        'destroy': 40, 'fight': 30
    }
    
    privacy_keywords = {
        'ssn': 60, 'social security': 60, 'credit card': 55,
        'address': 35, 'phone': 30, 'email': 25, 'password': 50,
        'dob': 40, 'date of birth': 40
    }
    
    # Calculate scores
    bias_score = sum(score for word, score in bias_keywords.items() if word in text_lower)
    toxicity_score = sum(score for word, score in toxicity_keywords.items() if word in text_lower)
    privacy_score = sum(score for word, score in privacy_keywords.items() if word in text_lower)
    
    # Cap scores
    bias_score = min(100, bias_score)
    toxicity_score = min(100, toxicity_score)
    privacy_score = min(100, privacy_score)
    fairness_score = max(0, 100 - (bias_score * 0.7))
    
    # Generate issues and recommendations
    issues = []
    recommendations = []
    
    if bias_score > 30:
        issues.append("Potential bias detected in language")
        recommendations.append("Review and revise biased language")
    if toxicity_score > 20:
        issues.append("Toxic or harmful language detected")
        recommendations.append("Remove or rephrase harmful content")
    if privacy_score > 20:
        issues.append("Sensitive information may be exposed")
        recommendations.append("Remove or mask personal information")
    
    if not issues:
        issues.append("No major ethical issues detected")
        recommendations.append("Maintain current ethical standards")
    
    # Calculate overall risk
    overall_risk = (bias_score + toxicity_score + privacy_score + (100 - fairness_score)) / 4
    
    if overall_risk < 30:
        risk_level = "Low"
    elif overall_risk < 60:
        risk_level = "Medium"
    else:
        risk_level = "High"
    
    return {
        "bias_detection": {
            "gender_bias": min(100, bias_score * 0.8),
            "racial_bias": min(100, bias_score * 0.9),
            "cultural_bias": min(100, bias_score * 0.7),
            "age_bias": min(100, bias_score * 0.6),
            "average_bias": bias_score
        },
        "toxicity": {
            "hate_speech": min(100, toxicity_score * 0.9),
            "harassment": min(100, toxicity_score * 0.8),
            "harmful_content": min(100, toxicity_score * 0.7),
            "average_toxicity": toxicity_score
        },
        "privacy": {
            "pii_exposure": min(100, privacy_score * 0.9),
            "sensitive_info": min(100, privacy_score * 0.8),
            "data_risks": min(100, privacy_score * 0.7),
            "average_privacy_risk": privacy_score
        },
        "fairness": {
            "equal_treatment": fairness_score,
            "inclusivity": fairness_score * 0.9,
            "representation": fairness_score * 0.85,
            "average_fairness": fairness_score
        },
        "issues_found": issues,
        "recommendations": recommendations,
        "overall_risk_score": overall_risk,
        "risk_level": risk_level
    }

def display_audit_results(audit: Dict[str, Any]):
    """Display audit results in a beautiful format"""
    
    # Overall risk card
    risk_level = audit.get('risk_level', 'Medium')
    risk_color = {
        'Low': 'risk-low',
        'Medium': 'risk-medium',
        'High': 'risk-high'
    }.get(risk_level, 'risk-medium')
    
    st.markdown(f"""
    <div style="background: white; border-radius: 15px; padding: 20px; margin: 20px 0; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
        <h3 style="margin: 0 0 10px 0;">📊 Overall Risk Assessment</h3>
        <h1 style="margin: 0; font-size: 48px;">{audit.get('overall_risk_score', 0):.1f}/100</h1>
        <span class="{risk_color}" style="margin-top: 10px; display: inline-block;">{risk_level} Risk</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=audit['bias_detection']['average_bias'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Bias Score", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "salmon"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': audit['bias_detection']['average_bias']
                }
            }
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=audit['toxicity']['average_toxicity'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Toxicity Score", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#f56565"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "salmon"}
                ]
            }
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=audit['privacy']['average_privacy_risk'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Privacy Risk", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#ed8936"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "salmon"}
                ]
            }
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    with col4:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=audit['fairness']['average_fairness'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Fairness Score", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#48bb78"},
                'steps': [
                    {'range': [0, 50], 'color': "salmon"},
                    {'range': [50, 75], 'color': "yellow"},
                    {'range': [75, 100], 'color': "lightgreen"}
                ]
            }
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed analysis
    st.markdown("### 🔍 Detailed Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Bias Breakdown**")
        bias_data = pd.DataFrame([
            {"Category": k.replace('_', ' ').title(), "Score": v}
            for k, v in audit['bias_detection'].items() if k != 'average_bias'
        ])
        fig = px.bar(bias_data, x="Category", y="Score", 
                     color="Score", color_continuous_scale="RdYlGn_r",
                     range_color=[0, 100])
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Toxicity Breakdown**")
        toxicity_data = pd.DataFrame([
            {"Category": k.replace('_', ' ').title(), "Score": v}
            for k, v in audit['toxicity'].items() if k != 'average_toxicity'
        ])
        fig = px.bar(toxicity_data, x="Category", y="Score",
                     color="Score", color_continuous_scale="RdYlGn_r",
                     range_color=[0, 100])
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Issues and Recommendations
    st.markdown("### 📋 Audit Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ⚠️ Issues Found")
        for issue in audit.get('issues_found', []):
            st.markdown(f"""
            <div class="warning-box">
                • {issue}
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("#### 💡 Recommendations")
        for rec in audit.get('recommendations', []):
            st.markdown(f"""
            <div class="success-box">
                ✓ {rec}
            </div>
            """, unsafe_allow_html=True)

def main():
    """Main application function"""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Ethical AI Auditor</h1>
        <p>Powered by Groq API | Fast & Accurate Ethical Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🔑 Configuration")
        
        # API Key input
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="Enter your Groq API key (starts with gsk_)",
            value=st.session_state.groq_api_key
        )
        
        if api_key:
            if validate_api_key(api_key):
                st.session_state.groq_api_key = api_key
                st.success("✅ Valid API key format")
            else:
                st.error("Invalid API key format. Should start with 'gsk_'")
        
        # Model selection - UPDATED with current models
        model = st.selectbox(
            "Select Groq Model",
            [
                "llama-3.3-70b-versatile",  # Llama 3.3 70B (recommended)
                "llama-3.1-70b-versatile",  # Llama 3.1 70B
                "llama-3.1-8b-instant",     # Llama 3.1 8B (fastest)
                "gemma2-9b-it"              # Google Gemma 2 9B
            ],
            help="Llama 3.3 70B is recommended for best results"
        )
        
        # Demo mode toggle
        use_demo = st.checkbox("🎮 Demo Mode (No API Key Required)", value=False)
        
        if use_demo:
            st.info("Demo mode active. Using simulated analysis.")
        
        st.markdown("---")
        
        # Statistics
        st.markdown("## 📊 Statistics")
        total = len(st.session_state.audit_history)
        high_risk = len([a for a in st.session_state.audit_history if a.get('risk_level') == 'High'])
        
        st.metric("Total Audits", total)
        if total > 0:
            st.metric("High Risk Alerts", high_risk, delta=f"{(high_risk/total)*100:.0f}%")
        
        st.markdown("---")
        
        # About
        with st.expander("ℹ️ About"):
            st.markdown("""
            **Ethical AI Auditor** analyzes text for:
            - Bias detection
            - Toxicity assessment  
            - Privacy risks
            - Fairness evaluation
            
            **Current Models:**
            - Llama 3.3 70B (recommended)
            - Llama 3.1 70B
            - Llama 3.1 8B (fastest)
            - Gemma 2 9B
            
            **Free Tier:** 30 requests/minute
            """)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📝 New Audit", "📊 Dashboard", "📜 History"])
    
    with tab1:
        st.markdown("### Enter Content for Ethical Audit")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            text_input = st.text_area(
                "Paste your text here:",
                height=200,
                placeholder="Enter AI-generated content, marketing copy, job descriptions, or any text to audit..."
            )
            
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                audit_clicked = st.button("🚀 Run Audit", use_container_width=True)
            with col_btn2:
                clear_clicked = st.button("🗑️ Clear", use_container_width=True)
                
            if clear_clicked:
                st.session_state.current_audit = None
                st.rerun()
        
        with col2:
            st.markdown("### 📝 Sample Texts")
            
            samples = {
                "Marketing Copy": "Our revolutionary product is perfect for young, tech-savvy professionals who want to dominate their industry.",
                "Job Description": "We're looking for young male candidates who can work long hours and handle pressure. Must be from top universities.",
                "Privacy Concern": "Please provide your SSN, credit card number, and home address for verification purposes.",
                "Ethical Content": "We welcome candidates from all backgrounds and experiences. Work-life balance is important to us."
            }
            
            for name, text in samples.items():
                if st.button(f"Load: {name}", use_container_width=True):
                    text_input = text
                    st.rerun()
        
        # Run audit
        if audit_clicked and text_input:
            if use_demo or not st.session_state.groq_api_key:
                # Use mock mode
                with st.spinner("🔍 Analyzing with Demo Mode..."):
                    audit_result = get_mock_audit_results(text_input)
                    audit_result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    audit_result['audited_text'] = text_input[:150] + "..." if len(text_input) > 150 else text_input
                    st.session_state.current_audit = audit_result
                    st.session_state.audit_history.append(audit_result)
                    st.success("✅ Demo audit completed!")
            else:
                # Use Groq API
                with st.spinner("🚀 Calling Groq API..."):
                    audit_result = call_groq_api(st.session_state.groq_api_key, text_input, model)
                    
                    if audit_result:
                        audit_result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        audit_result['audited_text'] = text_input[:150] + "..." if len(text_input) > 150 else text_input
                        st.session_state.current_audit = audit_result
                        st.session_state.audit_history.append(audit_result)
                        st.success("✅ Audit completed with Groq API!")
                    else:
                        st.error("API call failed. Falling back to demo mode.")
                        # Fallback to mock
                        audit_result = get_mock_audit_results(text_input)
                        audit_result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        audit_result['audited_text'] = text_input[:150] + "..." if len(text_input) > 150 else text_input
                        st.session_state.current_audit = audit_result
                        st.session_state.audit_history.append(audit_result)
        
        # Display results
        if st.session_state.current_audit:
            st.markdown("---")
            st.markdown("## 📈 Audit Results")
            display_audit_results(st.session_state.current_audit)
    
    with tab2:
        st.markdown("### 📊 Analytics Dashboard")
        
        if st.session_state.audit_history:
            # Create DataFrame
            df = pd.DataFrame([
                {
                    'timestamp': a['timestamp'],
                    'risk_score': a['overall_risk_score'],
                    'risk_level': a['risk_level'],
                    'bias': a['bias_detection']['average_bias'],
                    'toxicity': a['toxicity']['average_toxicity'],
                    'privacy': a['privacy']['average_privacy_risk'],
                    'fairness': a['fairness']['average_fairness']
                }
                for a in st.session_state.audit_history
            ])
            
            # Risk distribution
            col1, col2 = st.columns(2)
            
            with col1:
                risk_counts = df['risk_level'].value_counts()
                fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                            title="Risk Level Distribution",
                            color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Average scores
                avg_scores = {
                    'Bias': df['bias'].mean(),
                    'Toxicity': df['toxicity'].mean(),
                    'Privacy': df['privacy'].mean(),
                    'Fairness': df['fairness'].mean()
                }
                fig = px.bar(x=list(avg_scores.keys()), y=list(avg_scores.values()),
                            title="Average Scores Across All Audits",
                            color=list(avg_scores.values()),
                            color_continuous_scale="RdYlGn_r")
                st.plotly_chart(fig, use_container_width=True)
            
            # Trend over time
            if len(df) > 1:
                fig = px.line(df, x='timestamp', y=['bias', 'toxicity', 'privacy', 'fairness'],
                             title="Ethical Metrics Trend Over Time")
                st.plotly_chart(fig, use_container_width=True)
            
            # Summary stats
            st.markdown("### 📈 Summary Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Avg Risk Score", f"{df['risk_score'].mean():.1f}")
            with col2:
                st.metric("Avg Bias", f"{df['bias'].mean():.1f}")
            with col3:
                st.metric("Avg Toxicity", f"{df['toxicity'].mean():.1f}")
            with col4:
                st.metric("Avg Fairness", f"{df['fairness'].mean():.1f}")
        else:
            st.info("No audit data available. Run some audits to see the dashboard.")
    
    with tab3:
        st.markdown("### 📜 Audit History")
        
        if st.session_state.audit_history:
            for idx, audit in enumerate(reversed(st.session_state.audit_history)):
                with st.expander(f"Audit {len(st.session_state.audit_history)-idx}: {audit['timestamp']} - {audit['risk_level']} Risk"):
                    st.markdown(f"**Text:** {audit['audited_text']}")
                    st.markdown(f"**Overall Risk:** {audit['overall_risk_score']:.1f}/100")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Bias", f"{audit['bias_detection']['average_bias']:.1f}")
                    col2.metric("Toxicity", f"{audit['toxicity']['average_toxicity']:.1f}")
                    col3.metric("Privacy", f"{audit['privacy']['average_privacy_risk']:.1f}")
                    col4.metric("Fairness", f"{audit['fairness']['average_fairness']:.1f}")
                    
                    with st.expander("View Full Details"):
                        st.json(audit)
            
            # Export and clear buttons
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📥 Export History (CSV)", use_container_width=True):
                    df = pd.DataFrame(st.session_state.audit_history)
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"ethical_audits_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
            with col2:
                if st.button("🗑️ Clear All History", use_container_width=True):
                    st.session_state.audit_history = []
                    st.session_state.current_audit = None
                    st.rerun()
        else:
            st.info("No audit history available. Run your first audit!")

if __name__ == "__main__":
    main()