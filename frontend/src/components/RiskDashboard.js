import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Chart as ChartJS, ArcElement, Tooltip, Legend, CategoryScale,
         LinearScale, BarElement, PointElement, LineElement } from 'chart.js';
import { Doughnut, Bar } from 'react-chartjs-2';

ChartJS.register(ArcElement, Tooltip, Legend, CategoryScale,
                 LinearScale, BarElement, PointElement, LineElement);

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function RiskDashboard() {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    axios.get(`${API_URL}/metrics`)
      .then(res => { setMetrics(res.data); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-center py-12">Loading metrics...</div>;
  if (!metrics || metrics.message) {
    return (
      <div className="bg-white rounded-xl shadow-md p-8 text-center">
        <h2 className="text-xl font-bold mb-4">Risk Visualization Dashboard</h2>
        <p className="text-gray-500 mb-4">
          No metrics available yet. Run the training pipeline first:
        </p>
        <code className="bg-gray-100 px-4 py-2 rounded text-sm">
          python backend/training/train_pipeline.py
        </code>
      </div>
    );
  }

  // Prepare chart data
  const datasetDistribution = {
    labels: ['Job Fraud', 'SMS Spam', 'Phishing'],
    datasets: [{
      data: [17879, 5574, 11055],
      backgroundColor: ['#3B82F6', '#8B5CF6', '#EC4899'],
      borderWidth: 2
    }]
  };

  // Model performance comparison
  const getModelNames = (taskMetrics) => {
    return Object.keys(taskMetrics).filter(k =>
      typeof taskMetrics[k] === 'object' && taskMetrics[k].accuracy !== undefined
    );
  };

  const buildBarData = (taskMetrics, label) => {
    const names = getModelNames(taskMetrics);
    return {
      labels: names,
      datasets: [
        { label: 'Accuracy', data: names.map(n => taskMetrics[n].accuracy), backgroundColor: '#3B82F6' },
        { label: 'F1 Score', data: names.map(n => taskMetrics[n].f1), backgroundColor: '#10B981' },
        { label: 'ROC-AUC', data: names.map(n => taskMetrics[n].roc_auc || 0), backgroundColor: '#F59E0B' },
      ]
    };
  };

  return (
    <div className="space-y-6">
      <h2 className="text-xl font-bold text-gray-800">Risk Visualization Dashboard</h2>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <StatCard title="Datasets" value="3" subtitle="Real-world datasets" color="blue" />
        <StatCard title="Total Samples" value="34,508" subtitle="Across all datasets" color="green" />
        <StatCard title="Models Trained" value={
          Object.keys(metrics.job_fraud || {}).filter(k => typeof metrics.job_fraud[k] === 'object').length +
          Object.keys(metrics.sms_spam || {}).filter(k => typeof metrics.sms_spam[k] === 'object').length +
          Object.keys(metrics.phishing || {}).filter(k => typeof metrics.phishing[k] === 'object').length
        } subtitle="Classification models" color="purple" />
        <StatCard title="Graph Nodes" value={metrics.graph_analysis?.num_nodes || 'N/A'}
          subtitle="Fraud network" color="pink" />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl shadow-md p-6">
          <h3 className="font-bold mb-4">Dataset Distribution</h3>
          <div className="w-64 mx-auto">
            <Doughnut data={datasetDistribution} />
          </div>
        </div>

        {metrics.job_fraud && (
          <div className="bg-white rounded-xl shadow-md p-6">
            <h3 className="font-bold mb-4">Job Fraud Model Performance</h3>
            <Bar data={buildBarData(metrics.job_fraud, 'Job Fraud')}
              options={{ scales: { y: { beginAtZero: true, max: 1 } } }} />
          </div>
        )}

        {metrics.sms_spam && (
          <div className="bg-white rounded-xl shadow-md p-6">
            <h3 className="font-bold mb-4">SMS Spam Model Performance</h3>
            <Bar data={buildBarData(metrics.sms_spam, 'SMS Spam')}
              options={{ scales: { y: { beginAtZero: true, max: 1 } } }} />
          </div>
        )}

        {metrics.phishing && (
          <div className="bg-white rounded-xl shadow-md p-6">
            <h3 className="font-bold mb-4">Phishing Detection Performance</h3>
            <Bar data={buildBarData(metrics.phishing, 'Phishing')}
              options={{ scales: { y: { beginAtZero: true, max: 1 } } }} />
          </div>
        )}
      </div>

      {/* Graph Analysis */}
      {metrics.graph_analysis && (
        <div className="bg-white rounded-xl shadow-md p-6">
          <h3 className="font-bold mb-4">Graph Fraud Network Analysis</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <Metric label="Nodes" value={metrics.graph_analysis.num_nodes} />
            <Metric label="Edges" value={metrics.graph_analysis.num_edges} />
            <Metric label="Communities" value={metrics.graph_analysis.num_communities || 'N/A'} />
            <Metric label="Suspicious Clusters" value={metrics.graph_analysis.num_suspicious_clusters || 0} />
          </div>
        </div>
      )}

      {/* Anomaly Detection */}
      {metrics.anomaly_detection && (
        <div className="bg-white rounded-xl shadow-md p-6">
          <h3 className="font-bold mb-4">Anomaly Detection Results</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <Metric label="Anomalies Found" value={metrics.anomaly_detection.anomalies_detected} />
            <Metric label="Avg IF Score" value={metrics.anomaly_detection.mean_if_score?.toFixed(3)} />
            <Metric label="Avg LOF Score" value={metrics.anomaly_detection.mean_lof_score?.toFixed(3)} />
            <Metric label="Fraud Correlation" value={metrics.anomaly_detection.fraud_correlation?.toFixed(3)} />
          </div>
        </div>
      )}
    </div>
  );
}

function StatCard({ title, value, subtitle, color }) {
  const colors = {
    blue: 'from-blue-500 to-blue-600',
    green: 'from-green-500 to-green-600',
    purple: 'from-purple-500 to-purple-600',
    pink: 'from-pink-500 to-pink-600',
  };

  return (
    <div className={`bg-gradient-to-br ${colors[color]} text-white rounded-xl p-5 shadow-md`}>
      <p className="text-sm opacity-80">{title}</p>
      <p className="text-3xl font-bold mt-1">{value}</p>
      <p className="text-xs opacity-70 mt-1">{subtitle}</p>
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div className="text-center p-3 bg-gray-50 rounded-lg">
      <p className="text-2xl font-bold text-gray-800">{value}</p>
      <p className="text-sm text-gray-500">{label}</p>
    </div>
  );
}

export default RiskDashboard;
