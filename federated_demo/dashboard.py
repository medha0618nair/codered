"""
Streamlit Dashboard for Federated Learning Visualization
Real-time monitoring of global accuracy, client metrics, and privacy parameters
"""

import streamlit as st
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Federated Learning Dashboard",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .title-section {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
    <div class="title-section">
    <h1>🔐 Federated Learning Dashboard</h1>
    <p>Privacy-Preserving Machine Learning with Differential Privacy</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar for configuration
st.sidebar.title("⚙️ Configuration")

# Load history file
history_file = "fl_history.json"
if os.path.exists(history_file):
    with open(history_file, 'r') as f:
        history = json.load(f)
else:
    st.sidebar.warning("No FL history found. Run fed_main.py first.")
    st.stop()

# Extract metrics
if history:
    rounds = [h['round'] for h in history]
    global_accuracies = [h['global_accuracy'] for h in history]
    
    # Get client info from last round
    num_clients = len(history[-1]['client_accuracies'])
    
    st.sidebar.metric("Total Rounds", len(history))
    st.sidebar.metric("Number of Clients", num_clients)
    
    # Display privacy parameters (from dp_utils)
    st.sidebar.subheader("Privacy Parameters")
    epsilon = st.sidebar.slider("Epsilon (ε)", 0.1, 10.0, 1.0, step=0.1,
                               help="Privacy budget - smaller = more private")
    clipping_norm = st.sidebar.slider("Clipping Norm (C)", 0.5, 5.0, 1.0, step=0.1,
                                     help="Gradient clipping threshold")
    
    # Calculate sigma (noise scale)
    delta = 1e-5
    sigma = np.sqrt(2 * np.log(1.25 / delta)) * clipping_norm / epsilon if epsilon > 0 else np.inf
    
    st.sidebar.metric("Noise Scale (σ)", f"{sigma:.4f}")
else:
    st.error("No data available")
    st.stop()

# Main dashboard tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Global Metrics",
    "👥 Client Details",
    "🎯 Accuracy Trends",
    "🔐 Privacy Analysis"
])

# TAB 1: Global Metrics
with tab1:
    st.subheader("Global Model Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Final Global Accuracy",
            f"{global_accuracies[-1]:.4f}",
            f"{global_accuracies[-1] - global_accuracies[0]:.4f}" if len(global_accuracies) > 1 else "N/A"
        )
    
    with col2:
        avg_accuracy = np.mean(global_accuracies)
        st.metric("Average Accuracy", f"{avg_accuracy:.4f}")
    
    with col3:
        max_accuracy = np.max(global_accuracies)
        st.metric("Best Accuracy", f"{max_accuracy:.4f}")
    
    with col4:
        st.metric("Communication Rounds", len(history))
    
    # Global accuracy trend
    st.subheader("Global Accuracy Over Rounds")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rounds,
        y=global_accuracies,
        mode='lines+markers',
        name='Global Accuracy',
        line=dict(color='#667eea', width=3),
        marker=dict(size=10, symbol='circle'),
        hovertemplate='<b>Round %{x}</b><br>Accuracy: %{y:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Global Model Accuracy Progression",
        xaxis_title="Communication Round",
        yaxis_title="Accuracy",
        hovermode='x unified',
        plot_bgcolor='rgba(240, 242, 246, 0.5)',
        paper_bgcolor='white',
        height=400,
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)

# TAB 2: Client Details
with tab2:
    st.subheader("Client Performance Metrics")
    
    # Create table with client metrics from last round
    last_round = history[-1]
    client_data = {
        'Client ID': [f'Client {i}' for i in range(num_clients)],
        'Final Accuracy': last_round['client_accuracies'],
        'Adaptive Weight': last_round['adaptive_weights']
    }
    
    df_clients = pd.DataFrame(client_data)
    
    # Display as styled table
    st.dataframe(
        df_clients.style.format({
            'Final Accuracy': '{:.4f}',
            'Adaptive Weight': '{:.4f}'
        }).highlight_max(subset=['Final Accuracy'], color='#90EE90'),
        use_container_width=True
    )
    
    # Client accuracy comparison
    st.subheader("Client Accuracy Comparison (Last Round)")
    
    fig = go.Figure()
    
    for client_id in range(num_clients):
        client_accuracies = [h['client_accuracies'][client_id] for h in history]
        fig.add_trace(go.Scatter(
            x=rounds,
            y=client_accuracies,
            mode='lines+markers',
            name=f'Client {client_id}',
            hovertemplate=f'<b>Client {client_id}</b><br>Round %{{x}}<br>Accuracy: %{{y:.4f}}<extra></extra>'
        ))
    
    fig.update_layout(
        title="Client Local Accuracies Over Rounds",
        xaxis_title="Communication Round",
        yaxis_title="Accuracy",
        hovermode='x unified',
        plot_bgcolor='rgba(240, 242, 246, 0.5)',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Adaptive weights visualization
    st.subheader("Adaptive Weights (Health-FedNet)")
    
    fig = go.Figure(data=[
        go.Bar(
            x=[f'Client {i}' for i in range(num_clients)],
            y=last_round['adaptive_weights'],
            marker_color=['#667eea', '#764ba2', '#f093fb'],
            text=[f'{w:.4f}' for w in last_round['adaptive_weights']],
            textposition='auto',
            hovertemplate='<b>%{x}</b><br>Weight: %{y:.4f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title="Softmax-Based Adaptive Weights (Weighted Averaging)",
        yaxis_title="Weight",
        plot_bgcolor='rgba(240, 242, 246, 0.5)',
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

# TAB 3: Accuracy Trends
with tab3:
    st.subheader("Detailed Accuracy Analysis")
    
    # Create detailed metrics table
    metrics_data = []
    for h in history:
        metrics_data.append({
            'Round': h['round'],
            'Global Accuracy': h['global_accuracy'],
            'Client 0 Acc': h['client_accuracies'][0] if len(h['client_accuracies']) > 0 else 0,
            'Client 1 Acc': h['client_accuracies'][1] if len(h['client_accuracies']) > 1 else 0,
            'Client 2 Acc': h['client_accuracies'][2] if len(h['client_accuracies']) > 2 else 0,
            'Weight 0': h['adaptive_weights'][0] if len(h['adaptive_weights']) > 0 else 0,
            'Weight 1': h['adaptive_weights'][1] if len(h['adaptive_weights']) > 1 else 0,
            'Weight 2': h['adaptive_weights'][2] if len(h['adaptive_weights']) > 2 else 0,
        })
    
    df_metrics = pd.DataFrame(metrics_data)
    
    st.dataframe(
        df_metrics.style.format({col: '{:.4f}' for col in df_metrics.columns if col != 'Round'}),
        use_container_width=True
    )
    
    # Improvement calculation
    st.subheader("Training Progress")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        improvement = ((global_accuracies[-1] - global_accuracies[0]) / global_accuracies[0] * 100) if global_accuracies[0] > 0 else 0
        st.metric("Accuracy Improvement", f"{improvement:.2f}%")
    
    with col2:
        avg_client_acc = np.mean(last_round['client_accuracies'])
        st.metric("Average Client Accuracy", f"{avg_client_acc:.4f}")
    
    with col3:
        weight_variance = np.var(last_round['adaptive_weights'])
        st.metric("Weight Distribution Variance", f"{weight_variance:.6f}")

# TAB 4: Privacy Analysis
with tab4:
    st.subheader("Differential Privacy Metrics")
    
    # Privacy parameters display
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Privacy Budget (ε)", f"{epsilon:.2f}",
                 help="Smaller epsilon = stronger privacy guarantee")
    
    with col2:
        st.metric("Clipping Norm (C)", f"{clipping_norm:.2f}",
                 help="Maximum gradient norm before clipping")
    
    with col3:
        st.metric("Noise Scale (σ)", f"{sigma:.4f}",
                 help="Gaussian noise standard deviation")
    
    with col4:
        delta = 1e-5
        st.metric("Privacy Failure (δ)", f"{delta:.2e}",
                 help="Probability of privacy breach")
    
    # Privacy-Utility Tradeoff explanation
    st.subheader("Privacy-Utility Tradeoff (Tayyeh & Al-Jumaili, 2024)")
    
    st.markdown("""
    **Differential Privacy Mechanism:**
    
    Each client applies:
    1. **Gradient Clipping**: Bounds the influence of any single data point
       - Formula: ||g|| ≤ C (clipping norm)
    
    2. **Gaussian Noise Addition**: Adds calibrated noise for privacy
       - Formula: σ = √(2 ln(1.25/δ)) × C / ε
       - Larger σ = more privacy, less accuracy
    
    **Current Configuration:**
    - **ε** (epsilon) = {:.2f}: Privacy budget
      - Smaller ε → Stronger privacy guarantee
      - Larger ε → Better model accuracy
    - **δ** (delta) = {:.2e}: Probability of privacy failure
    - **C** (clipping norm) = {:.2f}: Gradient clipping threshold
    - **σ** (sigma) = {:.4f}: Applied noise scale
    """.format(epsilon, delta, clipping_norm, sigma))
    
    # Visualization of privacy-utility curve
    st.subheader("Privacy-Utility Tradeoff Visualization")
    
    epsilons = np.linspace(0.1, 10, 50)
    sigmas = np.sqrt(2 * np.log(1.25 / delta)) * clipping_norm / epsilons
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epsilons,
        y=sigmas,
        mode='lines',
        name='Noise Scale vs Privacy Budget',
        line=dict(color='#ff6b6b', width=3),
        fill='tozeroy',
        fillcolor='rgba(255, 107, 107, 0.2)',
        hovertemplate='<b>ε = %{x:.2f}</b><br>σ = %{y:.4f}<extra></extra>'
    ))
    
    # Mark current position
    current_sigma = np.sqrt(2 * np.log(1.25 / delta)) * clipping_norm / epsilon
    fig.add_trace(go.Scatter(
        x=[epsilon],
        y=[current_sigma],
        mode='markers',
        name='Current Setting',
        marker=dict(size=15, color='#667eea', symbol='star'),
        hovertemplate='<b>Current</b><br>ε = %{x:.2f}<br>σ = %{y:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Noise Scale vs Privacy Budget (ε)",
        xaxis_title="Privacy Budget (ε) - Larger is less private",
        yaxis_title="Noise Scale (σ) - Larger adds more noise",
        hovermode='x unified',
        plot_bgcolor='rgba(240, 242, 246, 0.5)',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Key insights
    st.subheader("🔍 Key Privacy Insights")
    
    insights = f"""
    **Based on Current Configuration:**
    
    - **Privacy Strength**: σ = {sigma:.4f} means each gradient update has Gaussian noise
      with standard deviation {sigma:.4f}
    
    - **Clipping Effect**: Gradients are clipped to norm ≤ {clipping_norm:.2f} 
      before noise addition
    
    - **Privacy Guarantee**: (ε, δ) = ({epsilon:.2f}, {delta:.2e}) differential privacy
      - An adversary cannot distinguish individual data points with high confidence
    
    - **Trade-off**: 
      - Lower ε ({epsilon:.2f}) → Stronger privacy but less accurate models
      - Higher ε → More accurate but weaker privacy
    
    **References:**
    - Tayyeh & Al-Jumaili, 2024: DP-FL gradient clipping + noise addition
    - Health-FedNet, 2025: Adaptive aggregation for privacy-preserving FL
    """
    
    st.info(insights)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><strong>Federated Learning Prototype</strong></p>
    <p>Based on: Health-FedNet (Ali et al., 2025) & Differential Privacy FL (Tayyeh & Al-Jumaili, 2024)</p>
    <p style='font-size: 0.8em; color: gray;'>
        Built for privacy-preserving distributed machine learning in healthcare and sensitive domains
    </p>
</div>
""", unsafe_allow_html=True)
