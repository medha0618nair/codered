import React, { useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { colors_theme } from '../styles/theme';

const styles = {
    container: {
        padding: '24px',
        backgroundColor: colors_theme.lightGray,
        minHeight: '100vh',
    },
    header: {
        fontSize: '32px',
        fontWeight: 700,
        color: colors_theme.darkBlue,
        marginBottom: '32px',
        display: 'flex',
        alignItems: 'center',
        gap: '12px',
    },
    contentGrid: {
        display: 'grid',
        gridTemplateColumns: '1fr 1fr',
        gap: '24px',
        marginBottom: '32px',
    },
    card: {
        backgroundColor: colors_theme.white,
        borderRadius: '12px',
        padding: '24px',
        boxShadow: '0 2px 8px rgba(0,0,0,0.1)',
    },
    cardTitle: {
        fontSize: '18px',
        fontWeight: 700,
        color: colors_theme.darkBlue,
        marginBottom: '16px',
    },
    input: {
        width: '100%',
        padding: '12px',
        marginBottom: '12px',
        border: `1px solid ${colors_theme.lightGray}`,
        borderRadius: '8px',
        fontSize: '14px',
    },
    label: {
        fontSize: '13px',
        fontWeight: 600,
        color: colors_theme.darkBlue,
        marginBottom: '8px',
        display: 'block',
    },
    button: {
        backgroundColor: colors_theme.teal,
        color: colors_theme.white,
        border: 'none',
        padding: '12px 24px',
        borderRadius: '8px',
        fontSize: '14px',
        fontWeight: 600,
        cursor: 'pointer',
        width: '100%',
        marginTop: '16px',
    },
    riskBadge: (level) => ({
        display: 'inline-block',
        padding: '8px 16px',
        borderRadius: '8px',
        fontWeight: 600,
        fontSize: '14px',
        marginRight: '12px',
        backgroundColor:
            level === 'High' ? '#FADBD8' :
                level === 'Medium' ? '#FCF3CF' :
                    '#D5F4E6',
        color:
            level === 'High' ? colors_theme.alertRed :
                level === 'Medium' ? '#D68910' :
                    colors_theme.teal,
    }),
    resultCard: {
        backgroundColor: colors_theme.white,
        borderRadius: '12px',
        padding: '24px',
        boxShadow: '0 2px 8px rgba(0,0,0,0.1)',
        marginBottom: '24px',
    },
    resultLabel: {
        fontSize: '14px',
        fontWeight: 600,
        color: colors_theme.lightText,
        marginBottom: '8px',
    },
    resultValue: {
        fontSize: '28px',
        fontWeight: 700,
        color: colors_theme.darkBlue,
        marginBottom: '12px',
    },
    chatContainer: {
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
        maxHeight: '400px',
        overflowY: 'auto',
        marginBottom: '16px',
    },
    chatBubble: (isUser) => ({
        padding: '12px 16px',
        borderRadius: '8px',
        maxWidth: '80%',
        backgroundColor: isUser ? colors_theme.teal : colors_theme.lightGray,
        color: isUser ? colors_theme.white : colors_theme.darkGray,
        alignSelf: isUser ? 'flex-end' : 'flex-start',
        wordWrap: 'break-word',
    }),
};

export default function DoctorAssistantPage() {
    const [patientData, setPatientData] = useState({
        age: 65,
        systolic_bp: 140,
        diastolic_bp: 90,
        glucose: 180,
        heart_rate: 78,
        oxygen_saturation: 98,
        cholesterol: 220,
        bmi: 28,
        hemoglobin_a1c: 7.5,
        creatinine: 1.2,
    });

    const [predictions, setPredictions] = useState(null);
    const [loading, setLoading] = useState(false);
    const [chatMessages, setChatMessages] = useState([
        { text: 'Hello! I am your AI Assistant. Enter patient vitals to get risk predictions.', isUser: false },
    ]);

    const handleInputChange = (field, value) => {
        setPatientData({ ...patientData, [field]: parseFloat(value) });
    };

    const handlePrediction = async () => {
        setLoading(true);
        try {
            const response = await fetch('http://localhost:8000/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(patientData),
            });

            if (response.ok) {
                const data = await response.json();
                setPredictions(data);

                const predictionsText = `Patient Risk Assessment:
- Heart Disease: ${data.heart_risk_level} (${data.heart_risk_percent.toFixed(1)}%)
- Diabetes: ${data.diabetes_risk_level} (${data.diabetes_risk_percent.toFixed(1)}%)
- Sepsis: ${data.sepsis_risk_level} (${data.sepsis_risk_percent.toFixed(1)}%)`;

                setChatMessages([
                    ...chatMessages,
                    { text: `Age: ${patientData.age}, BP: ${patientData.systolic_bp}/${patientData.diastolic_bp}, Glucose: ${patientData.glucose}`, isUser: true },
                    { text: predictionsText, isUser: false },
                ]);
            }
        } catch (error) {
            alert('Prediction failed: ' + error.message);
        } finally {
            setLoading(false);
        }
    };

    const chartData = predictions ? [
        { name: 'Heart Disease', value: predictions.heart_risk_percent },
        { name: 'Diabetes', value: predictions.diabetes_risk_percent },
        { name: 'Sepsis', value: predictions.sepsis_risk_percent },
    ] : [];

    return (
        <div style={styles.container}>
            <div style={styles.header}>
                🩺 Doctor Assistant & Patient Risk Prediction
            </div>

            <div style={styles.contentGrid}>
                {/* Left: Patient Input */}
                <div style={styles.card}>
                    <div style={styles.cardTitle}>Patient Vitals</div>

                    <label style={styles.label}>Age (years)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.age}
                        onChange={(e) => handleInputChange('age', e.target.value)}
                    />

                    <label style={styles.label}>Systolic BP (mmHg)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.systolic_bp}
                        onChange={(e) => handleInputChange('systolic_bp', e.target.value)}
                    />

                    <label style={styles.label}>Diastolic BP (mmHg)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.diastolic_bp}
                        onChange={(e) => handleInputChange('diastolic_bp', e.target.value)}
                    />

                    <label style={styles.label}>Glucose (mg/dL)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.glucose}
                        onChange={(e) => handleInputChange('glucose', e.target.value)}
                    />

                    <label style={styles.label}>Heart Rate (bpm)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.heart_rate}
                        onChange={(e) => handleInputChange('heart_rate', e.target.value)}
                    />

                    <label style={styles.label}>O₂ Saturation (%)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.oxygen_saturation}
                        onChange={(e) => handleInputChange('oxygen_saturation', e.target.value)}
                    />

                    <label style={styles.label}>Cholesterol (mg/dL)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.cholesterol}
                        onChange={(e) => handleInputChange('cholesterol', e.target.value)}
                    />

                    <label style={styles.label}>BMI</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.bmi}
                        onChange={(e) => handleInputChange('bmi', e.target.value)}
                    />

                    <label style={styles.label}>HbA1c (%)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.hemoglobin_a1c}
                        onChange={(e) => handleInputChange('hemoglobin_a1c', e.target.value)}
                    />

                    <label style={styles.label}>Creatinine (mg/dL)</label>
                    <input
                        style={styles.input}
                        type="number"
                        value={patientData.creatinine}
                        onChange={(e) => handleInputChange('creatinine', e.target.value)}
                    />

                    <button style={styles.button} onClick={handlePrediction} disabled={loading}>
                        {loading ? 'Analyzing...' : '🔍 Get Risk Prediction'}
                    </button>
                </div>

                {/* Right: Chat & Results */}
                <div>
                    <div style={styles.card}>
                        <div style={styles.cardTitle}>Assistant Chat</div>
                        <div style={styles.chatContainer}>
                            {chatMessages.map((msg, i) => (
                                <div key={i} style={styles.chatBubble(msg.isUser)}>
                                    {msg.text}
                                </div>
                            ))}
                        </div>
                    </div>

                    {predictions && (
                        <div style={{ ...styles.card, marginTop: '24px' }}>
                            <div style={styles.cardTitle}>Risk Assessment</div>

                            <div style={styles.resultCard}>
                                <div style={styles.resultLabel}>❤️ Heart Disease Risk</div>
                                <div style={styles.resultValue}>{predictions.heart_risk_percent.toFixed(1)}%</div>
                                <span style={styles.riskBadge(predictions.heart_risk_level)}>
                                    {predictions.heart_risk_level}
                                </span>
                            </div>

                            <div style={styles.resultCard}>
                                <div style={styles.resultLabel}>🍬 Diabetes Risk</div>
                                <div style={styles.resultValue}>{predictions.diabetes_risk_percent.toFixed(1)}%</div>
                                <span style={styles.riskBadge(predictions.diabetes_risk_level)}>
                                    {predictions.diabetes_risk_level}
                                </span>
                            </div>

                            <div style={styles.resultCard}>
                                <div style={styles.resultLabel}>⚠️ Sepsis Risk</div>
                                <div style={styles.resultValue}>{predictions.sepsis_risk_percent.toFixed(1)}%</div>
                                <span style={styles.riskBadge(predictions.sepsis_risk_level)}>
                                    {predictions.sepsis_risk_level}
                                </span>
                            </div>
                        </div>
                    )}
                </div>
            </div>

            {/* Risk Chart */}
            {predictions && (
                <div style={styles.card}>
                    <div style={styles.cardTitle}>Risk Comparison Chart</div>
                    <ResponsiveContainer width="100%" height={300}>
                        <BarChart data={chartData}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="name" />
                            <YAxis domain={[0, 100]} />
                            <Tooltip formatter={(value) => `${value.toFixed(1)}%`} />
                            <Bar dataKey="value" fill={colors_theme.teal} />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            )}
        </div>
    );
}
