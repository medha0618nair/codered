import React, { useState } from 'react';
import { GlobalStyles, colors_theme } from './styles/theme';
import HospitalUploadPage from './pages/HospitalUploadPage';
import GlobalDashboardPage from './pages/GlobalDashboardPage';
import DoctorAssistantPage from './pages/DoctorAssistantPage';

const styles = {
    layout: {
        display: 'flex',
        height: '100vh',
        backgroundColor: colors_theme.lightGray,
    },
    sidebar: {
        width: '280px',
        backgroundColor: colors_theme.darkBlue,
        color: colors_theme.white,
        padding: '24px',
        boxShadow: '2px 0 8px rgba(0,0,0,0.1)',
        overflowY: 'auto',
    },
    logo: {
        fontSize: '24px',
        fontWeight: 700,
        marginBottom: '32px',
        display: 'flex',
        alignItems: 'center',
        gap: '12px',
    },
    navItem: (isActive) => ({
        padding: '16px',
        borderRadius: '8px',
        cursor: 'pointer',
        marginBottom: '12px',
        fontSize: '14px',
        fontWeight: 600,
        backgroundColor: isActive ? colors_theme.teal : 'transparent',
        transition: 'background-color 0.2s',
    }),
    content: {
        flex: 1,
        overflowY: 'auto',
    },
    footer: {
        padding: '16px 24px',
        borderTop: `1px solid ${colors_theme.lightGray}`,
        backgroundColor: colors_theme.white,
        fontSize: '12px',
        color: colors_theme.lightText,
        textAlign: 'center',
    },
};

export default function App() {
    const [currentPage, setCurrentPage] = useState('dashboard');

    const renderPage = () => {
        switch (currentPage) {
            case 'upload':
                return <HospitalUploadPage />;
            case 'dashboard':
                return <GlobalDashboardPage />;
            case 'doctor':
                return <DoctorAssistantPage />;
            default:
                return <GlobalDashboardPage />;
        }
    };

    return (
        <div style={styles.layout}>
            <style>{GlobalStyles}</style>

            {/* Sidebar */}
            <div style={styles.sidebar}>
                <div style={styles.logo}>
                    🏥 HealthFL
                </div>

                <nav>
                    <div
                        style={styles.navItem(currentPage === 'dashboard')}
                        onClick={() => setCurrentPage('dashboard')}
                    >
                        📊 Global Dashboard
                    </div>

                    <div
                        style={styles.navItem(currentPage === 'upload')}
                        onClick={() => setCurrentPage('upload')}
                    >
                        🏥 Hospital Upload
                    </div>

                    <div
                        style={styles.navItem(currentPage === 'doctor')}
                        onClick={() => setCurrentPage('doctor')}
                    >
                        🩺 Doctor Assistant
                    </div>
                </nav>

                <div style={{ marginTop: 'auto', paddingTop: '24px', borderTop: `1px solid ${colors_theme.teal}` }}>
                    <div style={{ fontSize: '12px', fontWeight: 600, marginBottom: '8px' }}>
                        Privacy-Preserving FL
                    </div>
                    <div style={{ fontSize: '11px', color: colors_theme.lightText, lineHeight: '1.6' }}>
                        Based on Health-FedNet (Ali et al., 2025) & Differential Privacy (Tayyeh & Al-Jumaili, 2024)
                    </div>
                </div>
            </div>

            {/* Main Content */}
            <div style={styles.content}>
                {renderPage()}
            </div>
        </div>
    );
}
