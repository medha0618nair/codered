#!/bin/bash

# Healthcare FL Platform - Complete Setup Script

echo "=========================================="
echo "Healthcare Federated Learning Platform"
echo "Setup & Installation Script"
echo "=========================================="
echo ""

# Check Python
echo "✓ Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found. Please install Python 3.9+."
    exit 1
fi
echo "  Python version: $(python3 --version)"
echo ""

# Check Node.js
echo "✓ Checking Node.js..."
if ! command -v node &> /dev/null; then
    echo "❌ Node.js not found. Please install Node.js 16+."
    exit 1
fi
echo "  Node version: $(node --version)"
echo "  npm version: $(npm --version)"
echo ""

# Backend Setup
echo "========== BACKEND SETUP =========="
echo ""
cd backend

echo "Creating Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""
echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing backend dependencies..."
pip install -q -r requirements.txt
echo "✓ Backend dependencies installed"
echo ""

cd ..

# Frontend Setup
echo "========== FRONTEND SETUP =========="
echo ""
cd frontend

echo "Installing Node dependencies..."
npm install --quiet
echo "✓ Frontend dependencies installed"
echo ""

cd ..

echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "📚 Next Steps:"
echo ""
echo "1️⃣  Start Backend (Terminal 1):"
echo "    cd backend"
echo "    source venv/bin/activate"
echo "    python app.py"
echo ""
echo "2️⃣  Start Frontend (Terminal 2):"
echo "    cd frontend"
echo "    npm run dev"
echo ""
echo "3️⃣  Open Browser:"
echo "    http://localhost:5173"
echo ""
echo "📖 API Documentation:"
echo "    http://localhost:8000/docs"
echo ""
