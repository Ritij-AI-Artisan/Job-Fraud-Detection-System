import React, { useState } from 'react';
import JobAnalyzer from './components/JobAnalyzer';
import SmsAnalyzer from './components/SmsAnalyzer';
import RiskDashboard from './components/RiskDashboard';
import ModelMetrics from './components/ModelMetrics';

const tabs = [
  { id: 'job', label: 'Job Scam Analyzer' },
  { id: 'sms', label: 'SMS/Email Scam Analyzer' },
  { id: 'risk', label: 'Risk Visualization' },
  { id: 'metrics', label: 'Model Performance' },
];

function App() {
  const [activeTab, setActiveTab] = useState('job');

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-gradient-to-r from-blue-700 to-indigo-800 text-white shadow-lg">
        <div className="max-w-7xl mx-auto px-4 py-6">
          <h1 className="text-3xl font-bold">AI-Driven Fraud Detection System</h1>
          <p className="mt-1 text-blue-200">
            Detecting fraudulent job posts, phishing, and online scams with advanced ML
          </p>
        </div>
      </header>

      {/* Navigation */}
      <nav className="bg-white shadow">
        <div className="max-w-7xl mx-auto px-4">
          <div className="flex space-x-1">
            {tabs.map(tab => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-6 py-3 text-sm font-medium border-b-2 transition-colors ${
                  activeTab === tab.id
                    ? 'border-blue-600 text-blue-600 bg-blue-50'
                    : 'border-transparent text-gray-600 hover:text-gray-800 hover:bg-gray-50'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 py-8">
        {activeTab === 'job' && <JobAnalyzer />}
        {activeTab === 'sms' && <SmsAnalyzer />}
        {activeTab === 'risk' && <RiskDashboard />}
        {activeTab === 'metrics' && <ModelMetrics />}
      </main>

      {/* Footer */}
      <footer className="bg-gray-800 text-gray-400 py-6 mt-12">
        <div className="max-w-7xl mx-auto px-4 text-center text-sm">
          <p>AI-Driven Fraudulent Job Post and Online Scam Detection System</p>
          <p className="mt-1">Research-grade ML platform with transformer ensemble, graph analysis, and explainable AI</p>
        </div>
      </footer>
    </div>
  );
}

export default App;
