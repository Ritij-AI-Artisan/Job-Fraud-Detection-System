import React, { useState } from 'react';
import axios from 'axios';
import RiskGauge from '../charts/RiskGauge';
import ExplanationPanel from './ExplanationPanel';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function JobAnalyzer() {
  const [form, setForm] = useState({
    title: '', company_profile: '', description: '',
    requirements: '', benefits: '', location: '',
    salary_range: '', telecommuting: 0,
    has_company_logo: 0, has_questions: 0,
    employment_type: '', required_experience: '',
    required_education: ''
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setForm(prev => ({
      ...prev,
      [name]: type === 'checkbox' ? (checked ? 1 : 0) : value
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const res = await axios.post(`${API_URL}/analyze_job`, form);
      setResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Analysis failed. Is the backend running?');
    }
    setLoading(false);
  };

  const loadExample = () => {
    setForm({
      title: 'Work From Home - Earn $5000/week!',
      company_profile: 'We are a global company looking for motivated individuals.',
      description: 'URGENT! Apply NOW for this amazing opportunity. No experience needed. Guaranteed income of $5000 per week working from home. Send registration fee of $50 to get started immediately.',
      requirements: 'No requirements needed. Anyone can apply. Must be 18+.',
      benefits: 'Unlimited earning potential. Be your own boss. Financial freedom guaranteed.',
      location: '', salary_range: '', telecommuting: 1,
      has_company_logo: 0, has_questions: 0,
      employment_type: '', required_experience: '',
      required_education: ''
    });
  };

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl shadow-md p-6">
        <div className="flex justify-between items-center mb-4">
          <h2 className="text-xl font-bold text-gray-800">Job Posting Fraud Analyzer</h2>
          <button onClick={loadExample}
            className="text-sm bg-yellow-100 text-yellow-700 px-3 py-1 rounded-full hover:bg-yellow-200">
            Load Suspicious Example
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Job Title *</label>
              <input name="title" value={form.title} onChange={handleChange}
                className="w-full border rounded-lg px-3 py-2 focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                required placeholder="e.g., Software Engineer" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Location</label>
              <input name="location" value={form.location} onChange={handleChange}
                className="w-full border rounded-lg px-3 py-2 focus:ring-2 focus:ring-blue-500" />
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Company Profile</label>
            <textarea name="company_profile" value={form.company_profile} onChange={handleChange}
              className="w-full border rounded-lg px-3 py-2 h-20 focus:ring-2 focus:ring-blue-500" />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Job Description *</label>
            <textarea name="description" value={form.description} onChange={handleChange}
              className="w-full border rounded-lg px-3 py-2 h-28 focus:ring-2 focus:ring-blue-500"
              required />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Requirements</label>
              <textarea name="requirements" value={form.requirements} onChange={handleChange}
                className="w-full border rounded-lg px-3 py-2 h-20 focus:ring-2 focus:ring-blue-500" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Benefits</label>
              <textarea name="benefits" value={form.benefits} onChange={handleChange}
                className="w-full border rounded-lg px-3 py-2 h-20 focus:ring-2 focus:ring-blue-500" />
            </div>
          </div>

          <div className="flex items-center space-x-6">
            <label className="flex items-center">
              <input type="checkbox" name="has_company_logo" checked={form.has_company_logo === 1}
                onChange={handleChange} className="mr-2" />
              <span className="text-sm">Has Company Logo</span>
            </label>
            <label className="flex items-center">
              <input type="checkbox" name="has_questions" checked={form.has_questions === 1}
                onChange={handleChange} className="mr-2" />
              <span className="text-sm">Has Screening Questions</span>
            </label>
            <label className="flex items-center">
              <input type="checkbox" name="telecommuting" checked={form.telecommuting === 1}
                onChange={handleChange} className="mr-2" />
              <span className="text-sm">Telecommuting</span>
            </label>
          </div>

          <button type="submit" disabled={loading}
            className="w-full bg-blue-600 text-white py-3 rounded-lg font-medium hover:bg-blue-700 disabled:opacity-50 transition-colors">
            {loading ? 'Analyzing...' : 'Analyze Job Posting'}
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
            <h3 className="text-lg font-bold mb-4">Risk Assessment</h3>
            <RiskGauge score={result.risk_score} level={result.risk_level} />
            <div className="mt-4 text-center">
              <p className="text-3xl font-bold">{result.fraud_probability.toFixed(1)}%</p>
              <p className="text-gray-500">Fraud Probability</p>
            </div>
          </div>
          <ExplanationPanel explanation={result.explanation} />
        </div>
      )}
    </div>
  );
}

export default JobAnalyzer;
