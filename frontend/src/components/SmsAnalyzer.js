import React, { useState } from 'react';
import axios from 'axios';
import RiskGauge from '../charts/RiskGauge';
import ExplanationPanel from './ExplanationPanel';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function SmsAnalyzer() {
  const [message, setMessage] = useState('');
  const [subject, setSubject] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const res = await axios.post(`${API_URL}/analyze_email`, {
        message, subject, sender: ''
      });
      setResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Analysis failed.');
    }
    setLoading(false);
  };

  const loadSpamExample = () => {
    setSubject('WINNER!!');
    setMessage('Congratulations! You have been selected as a winner of our $10,000 prize! Click here immediately to claim. Send your bank account details and SSN to verify your identity. This offer expires in 24 hours. Act NOW!');
  };

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl shadow-md p-6">
        <div className="flex justify-between items-center mb-4">
          <h2 className="text-xl font-bold text-gray-800">SMS / Email Scam Analyzer</h2>
          <button onClick={loadSpamExample}
            className="text-sm bg-yellow-100 text-yellow-700 px-3 py-1 rounded-full hover:bg-yellow-200">
            Load Spam Example
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Subject (optional)</label>
            <input value={subject} onChange={e => setSubject(e.target.value)}
              className="w-full border rounded-lg px-3 py-2 focus:ring-2 focus:ring-blue-500"
              placeholder="Email subject line" />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Message *</label>
            <textarea value={message} onChange={e => setMessage(e.target.value)}
              className="w-full border rounded-lg px-3 py-2 h-40 focus:ring-2 focus:ring-blue-500"
              required placeholder="Paste the suspicious message here..." />
          </div>
          <button type="submit" disabled={loading}
            className="w-full bg-indigo-600 text-white py-3 rounded-lg font-medium hover:bg-indigo-700 disabled:opacity-50">
            {loading ? 'Analyzing...' : 'Analyze Message'}
          </button>
        </form>

        {error && (
          <div className="mt-4 bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg">
            {error}
          </div>
        )}
      </div>

      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white rounded-xl shadow-md p-6">
            <h3 className="text-lg font-bold mb-4">Scam Risk Assessment</h3>
            <RiskGauge score={result.risk_score} level={result.risk_level} />
            <div className="mt-4 text-center">
              <p className="text-3xl font-bold">{result.fraud_probability.toFixed(1)}%</p>
              <p className="text-gray-500">Scam Probability</p>
            </div>
          </div>
          <ExplanationPanel explanation={result.explanation} />
        </div>
      )}
    </div>
  );
}

export default SmsAnalyzer;
