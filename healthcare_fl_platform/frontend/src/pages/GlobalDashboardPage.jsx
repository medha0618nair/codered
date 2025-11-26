import React, { useState, useEffect } from 'react';
import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, LineChart, Line } from 'recharts';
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
    gridContainer: {
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))',
        gap: '20px',
        marginBottom: '32px',
    },
    metricCard: {
        backgroundColor: colors_theme.white,
        borderRadius: '12px',
        padding: '20px',
        boxShadow: '0 2px 8px rgba(0,0,0,0.1)',
    },
    metricLabel: {
        fontSize: '12px',
        fontWeight: 600,
        color: colors_theme.lightText,
        textTransform: 'uppercase',
        letterSpacing: '0.5px',
        marginBottom: '8px',
    },
    metricValue: {
        fontSize: '32px',
        fontWeight: 700,
        color: colors_theme.darkBlue,
    },
    metricSubtext: {
        fontSize: '12px',
        color: colors_theme.lightText,
        marginTop: '8px',
    },
    chartCard: {
        backgroundColor: colors_theme.white,
        borderRadius: '12px',
        padding: '24px',
        boxShadow: '0 2px 8px rgba(0,0,0,0.1)',
        marginBottom: '24px',
    },
    chartTitle: {
        fontSize: '18px',
        fontWeight: 700,
        color: colors_theme.darkBlue,
        marginBottom: '16px',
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
        transition: 'background-color 0.2s',
    },
    privacyBadge: {
        backgroundColor: '#FEF5E7',
        border: `1px solid #F39C12`,
        color: '#D68910',
        padding: '12px 16px',
        borderRadius: '8px',
        fontSize: '12px',
        fontWeight: 600,
    },
};

const COLORS = [colors_theme.teal, colors_theme.darkBlue, '#E74C3C', '#F39C12'];

export default function GlobalDashboardPage() {
    const [globalData, setGlobalData] = useState(null);
    const [clients, setClients] = useState([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        fetchData();
        const interval = setInterval(fetchData, 5000); // Refresh every 5 seconds
        return () => clearInterval(interval);
    }, []);

    const fetchData = async () => {
        try {
            const [globalRes, clientsRes] = await Promise.all([
                fetch('http://localhost:8000/global-model'),
                fetch('http://localhost:8000/clients'),
            ]);

            if (globalRes.ok && clientsRes.ok) {
                setGlobalData(await globalRes.json());
                setClients(await clientsRes.json());
                setLoading(false);
            }
        } catch (error) {
            console.error('Failed to fetch data:', error);
        }
    };

    const handleAggregate = async () => {
        try {
            const response = await fetch('http://localhost:8000/aggregate', {
                method: 'POST',
            });
            if (response.ok) {
                fetchData();
                alert('Models aggregated successfully!');
            }
        } catch (error) {
            alert('Aggregation failed: ' + error.message);
        }
    };

    if (loading || !globalData) {
        return <div style={styles.container}>Loading...</div>;
    }

    const pieData = globalData.client_weights.map((weight, i) => ({
        name: `Hospital ${i + 1}`,
        value: weight,
    }));

    const barData = clients.map((client, i) => ({
        name: client.hospital_name || `Hospital ${i + 1}`,
        accuracy: (client.local_accuracy * 100).toFixed(1),
        datasetSize: client.dataset_size,
    }));

    return (
        <div style={styles.container}>
            <div style={styles.header}>
                📊 Global Model Dashboard
            </div>

            {/* Metrics Grid */}
            <div style={styles.gridContainer}>
                <div style={styles.metricCard}>
                    <div style={styles.metricLabel}>Global Accuracy</div>
                    <div style={styles.metricValue}>{(globalData.accuracy * 100).toFixed(1)}%</div>
                    <div style={styles.metricSubtext}>Average across all clients</div>
                </div>

                <div style={styles.metricCard}>
                    <div style={styles.metricLabel}>Contributing Hospitals</div>
                    <div style={styles.metricValue}>{globalData.num_clients}</div>
                    <div style={styles.metricSubtext}>{clients.length} active clients</div>
                </div>

                <div style={styles.metricCard}>
                    <div style={styles.metricLabel}>Aggregation Rounds</div>
                    <div style={styles.metricValue}>{globalData.aggregation_rounds}</div>
                    <div style={styles.metricSubtext}>{globalData.last_update ? 'Updated' : 'Never'}</div>
                </div>

                <div style={styles.metricCard}>
                    <div style={styles.metricLabel}>Privacy Budget (ε)</div>
                    <div style={styles.metricValue}>{globalData.privacy_params.epsilon}</div>
                    <div style={styles.metricSubtext}>Differential Privacy</div>
                </div>
            </div>

            {/* Privacy Badge */}
            <div style={{ marginBottom: '32px' }}>
                <div style={styles.privacyBadge}>
                    🔐 Privacy Settings: ε={globalData.privacy_params.epsilon}, σ={globalData.privacy_params.sigma.toFixed(4)}, C={globalData.privacy_params.clipping_norm}
                </div>
            </div>

            {/* Action Button */}
            <div style={{ marginBottom: '32px' }}>
                <button style={styles.button} onClick={handleAggregate}>
                    🔄 Trigger Model Aggregation
                </button>
            </div>

            {/* Charts */}
            <div style={styles.chartCard}>
                <div style={styles.chartTitle}>Hospital Contribution Weights (Adaptive)</div>
                <ResponsiveContainer width="100%" height={300}>
                    <PieChart>
                        <Pie data={pieData} cx="50%" cy="50%" labelLine={false} label={({ name, value }) => `${name}: ${(value * 100).toFixed(1)}%`} outerRadius={80} fill="#8884d8" dataKey="value">
                            {pieData.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                            ))}
                        </Pie>
                        <Tooltip />
                    </PieChart>
                </ResponsiveContainer>
            </div>

            <div style={styles.chartCard}>
                <div style={styles.chartTitle}>Hospital Accuracy Comparison</div>
                <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={barData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="name" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Bar dataKey="accuracy" fill={colors_theme.teal} />
                    </BarChart>
                </ResponsiveContainer>
            </div>

            {/* Client Details Table */}
            <div style={styles.chartCard}>
                <div style={styles.chartTitle}>Hospital Details</div>
                <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                    <thead>
                        <tr style={{ borderBottom: `2px solid ${colors_theme.lightGray}` }}>
                            <th style={{ textAlign: 'left', padding: '12px', color: colors_theme.darkBlue, fontWeight: 600 }}>Hospital</th>
                            <th style={{ textAlign: 'left', padding: '12px', color: colors_theme.darkBlue, fontWeight: 600 }}>Accuracy</th>
                            <th style={{ textAlign: 'left', padding: '12px', color: colors_theme.darkBlue, fontWeight: 600 }}>Dataset Size</th>
                            <th style={{ textAlign: 'left', padding: '12px', color: colors_theme.darkBlue, fontWeight: 600 }}>Adaptive Weight</th>
                        </tr>
                    </thead>
                    <tbody>
                        {clients.map((client, i) => (
                            <tr key={i} style={{ borderBottom: `1px solid ${colors_theme.lightGray}` }}>
                                <td style={{ padding: '12px' }}>{client.hospital_name || `Hospital ${i + 1}`}</td>
                                <td style={{ padding: '12px', color: colors_theme.teal, fontWeight: 600 }}>{(client.local_accuracy * 100).toFixed(1)}%</td>
                                <td style={{ padding: '12px' }}>{client.dataset_size.toLocaleString()}</td>
                                <td style={{ padding: '12px', fontWeight: 600 }}>{(globalData.client_weights[i] * 100).toFixed(1)}%</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </div>
    );
}
