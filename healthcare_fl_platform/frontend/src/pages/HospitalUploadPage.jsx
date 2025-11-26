import React, { useState } from 'react';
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
        gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
        gap: '24px',
        marginBottom: '32px',
    },
    card: {
        backgroundColor: colors_theme.white,
        borderRadius: '12px',
        padding: '24px',
        boxShadow: '0 2px 8px rgba(0,0,0,0.1)',
        transition: 'transform 0.2s, box-shadow 0.2s',
        cursor: 'pointer',
    },
    cardHover: {
        transform: 'translateY(-4px)',
        boxShadow: '0 4px 16px rgba(0,0,0,0.15)',
    },
    metricLabel: {
        fontSize: '14px',
        fontWeight: 500,
        color: colors_theme.lightText,
        marginBottom: '8px',
        textTransform: 'uppercase',
        letterSpacing: '0.5px',
    },
    metricValue: {
        fontSize: '36px',
        fontWeight: 700,
        color: colors_theme.darkBlue,
    },
    metricSubtext: {
        fontSize: '13px',
        color: colors_theme.lightText,
        marginTop: '8px',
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
    buttonHover: {
        backgroundColor: '#16A085',
    },
    uploadSection: {
        backgroundColor: colors_theme.white,
        borderRadius: '12px',
        padding: '32px',
        textAlign: 'center',
        border: `2px dashed ${colors_theme.teal}`,
        marginBottom: '32px',
    },
    uploadInput: {
        display: 'none',
    },
    uploadLabel: {
        cursor: 'pointer',
        fontSize: '16px',
        color: colors_theme.teal,
        fontWeight: 600,
    },
    successMessage: {
        backgroundColor: '#D5F4E6',
        border: `1px solid ${colors_theme.teal}`,
        color: colors_theme.darkBlue,
        padding: '16px',
        borderRadius: '8px',
        marginBottom: '16px',
    },
};

export default function HospitalUploadPage() {
    const [file, setFile] = useState(null);
    const [hospitalName, setHospitalName] = useState('');
    const [accuracy, setAccuracy] = useState(0.8);
    const [datasetSize, setDatasetSize] = useState(1000);
    const [uploading, setUploading] = useState(false);
    const [success, setSuccess] = useState(false);
    const [uploadHistory, setUploadHistory] = useState([]);

    const handleFileChange = (e) => {
        setFile(e.target.files[0]);
    };

    const handleUpload = async () => {
        if (!file || !hospitalName) {
            alert('Please fill in all fields');
            return;
        }

        setUploading(true);
        try {
            const formData = new FormData();
            formData.append('file', file);
            formData.append('hospital_name', hospitalName);
            formData.append('accuracy', accuracy);
            formData.append('dataset_size', datasetSize);

            const response = await fetch('http://localhost:8000/upload-model', {
                method: 'POST',
                body: formData,
            });

            if (response.ok) {
                const data = await response.json();
                setSuccess(true);
                setUploadHistory([
                    { hospital: hospitalName, accuracy: accuracy.toFixed(4), size: datasetSize, time: new Date().toLocaleTimeString() },
                    ...uploadHistory,
                ]);
                setFile(null);
                setHospitalName('');
                setAccuracy(0.8);
                setDatasetSize(1000);
                setTimeout(() => setSuccess(false), 3000);
            }
        } catch (error) {
            alert('Upload failed: ' + error.message);
        } finally {
            setUploading(false);
        }
    };

    return (
        <div style={styles.container}>
            <div style={styles.header}>
                🏥 Hospital Model Upload Portal
            </div>

            {success && <div style={styles.successMessage}>✓ Model uploaded successfully!</div>}

            <div style={styles.uploadSection}>
                <h2 style={{ color: colors_theme.darkBlue, marginBottom: '16px' }}>Upload Your Local Model</h2>
                <p style={{ color: colors_theme.lightText, marginBottom: '24px' }}>
                    Upload your hospital's trained model file (.pt or .json)
                </p>

                <div style={styles.gridContainer}>
                    <div style={styles.card}>
                        <label style={styles.metricLabel}>Hospital Name</label>
                        <input
                            type="text"
                            value={hospitalName}
                            onChange={(e) => setHospitalName(e.target.value)}
                            placeholder="e.g., Mayo Clinic, Stanford Medical"
                            style={{
                                width: '100%',
                                padding: '12px',
                                border: `1px solid ${colors_theme.lightGray}`,
                                borderRadius: '8px',
                                fontSize: '14px',
                                marginBottom: '12px',
                            }}
                        />
                    </div>

                    <div style={styles.card}>
                        <label style={styles.metricLabel}>Model Accuracy</label>
                        <input
                            type="number"
                            min="0"
                            max="1"
                            step="0.01"
                            value={accuracy}
                            onChange={(e) => setAccuracy(parseFloat(e.target.value))}
                            style={{
                                width: '100%',
                                padding: '12px',
                                border: `1px solid ${colors_theme.lightGray}`,
                                borderRadius: '8px',
                                fontSize: '14px',
                            }}
                        />
                    </div>

                    <div style={styles.card}>
                        <label style={styles.metricLabel}>Dataset Size</label>
                        <input
                            type="number"
                            min="1"
                            value={datasetSize}
                            onChange={(e) => setDatasetSize(parseInt(e.target.value))}
                            style={{
                                width: '100%',
                                padding: '12px',
                                border: `1px solid ${colors_theme.lightGray}`,
                                borderRadius: '8px',
                                fontSize: '14px',
                            }}
                        />
                    </div>
                </div>

                <div style={{ margin: '24px 0' }}>
                    <input
                        ref={(input) => (window.fileInput = input)}
                        style={styles.uploadInput}
                        type="file"
                        onChange={handleFileChange}
                        accept=".pt,.h5,.json,.pth"
                    />
                    <button
                        style={styles.button}
                        onClick={() => window.fileInput.click()}
                    >
                        📁 Choose Model File
                    </button>
                    {file && <p style={{ marginTop: '12px', color: colors_theme.teal }}>{file.name}</p>}
                </div>

                <button
                    style={{ ...styles.button, backgroundColor: colors_theme.darkBlue, marginTop: '16px' }}
                    onClick={handleUpload}
                    disabled={uploading}
                >
                    {uploading ? 'Uploading...' : '🚀 Upload Model'}
                </button>
            </div>

            <div style={{ ...styles.card, marginTop: '32px' }}>
                <h3 style={{ color: colors_theme.darkBlue, marginBottom: '16px' }}>Upload History</h3>
                {uploadHistory.length === 0 ? (
                    <p style={{ color: colors_theme.lightText }}>No uploads yet</p>
                ) : (
                    <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                        <thead>
                            <tr style={{ borderBottom: `1px solid ${colors_theme.lightGray}` }}>
                                <th style={{ textAlign: 'left', padding: '12px 0', color: colors_theme.darkBlue }}>Hospital</th>
                                <th style={{ textAlign: 'left', padding: '12px 0', color: colors_theme.darkBlue }}>Accuracy</th>
                                <th style={{ textAlign: 'left', padding: '12px 0', color: colors_theme.darkBlue }}>Dataset Size</th>
                                <th style={{ textAlign: 'left', padding: '12px 0', color: colors_theme.darkBlue }}>Time</th>
                            </tr>
                        </thead>
                        <tbody>
                            {uploadHistory.map((entry, i) => (
                                <tr key={i} style={{ borderBottom: `1px solid ${colors_theme.lightGray}` }}>
                                    <td style={{ padding: '12px 0' }}>{entry.hospital}</td>
                                    <td style={{ padding: '12px 0', color: colors_theme.teal, fontWeight: 600 }}>{entry.accuracy}</td>
                                    <td style={{ padding: '12px 0' }}>{entry.size.toLocaleString()}</td>
                                    <td style={{ padding: '12px 0', color: colors_theme.lightText }}>{entry.time}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                )}
            </div>
        </div>
    );
}
