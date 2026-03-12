import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Chart as ChartJS, ArcElement, Tooltip, Legend, CategoryScale,
         LinearScale, BarElement, PointElement, LineElement, Filler } from 'chart.js';
import { Line, Bar } from 'react-chartjs-2';

ChartJS.register(ArcElement, Tooltip, Legend, CategoryScale,
                 LinearScale, BarElement, PointElement, LineElement, Filler);

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function ModelMetrics() {
  const [metrics, setMetrics] = useState(null);
  const [selectedTask, setSelectedTask] = useState('job_fraud');

  useEffect(() => {
    axios.get(`${API_URL}/metrics`)
      .then(res => setMetrics(res.data))
      .catch(() => {});
  }, []);

  if (!metrics || metrics.message) {
    return (
      <div className="bg-white rounded-xl shadow-md p-8 text-center">
        <h2 className="text-xl font-bold mb-4">Model Performance Metrics</h2>
        <p className="text-gray-500">Run the training pipeline to see metrics here.</p>
      </div>
    );
  }

  const taskMetrics = metrics[selectedTask] || {};
  const modelNames = Object.keys(taskMetrics).filter(k =>
    typeof taskMetrics[k] === 'object' && taskMetrics[k].accuracy !== undefined
  );

  // ROC curve data
  const rocData = {
    datasets: modelNames.filter(n => taskMetrics[n].roc_curve).map((name, i) => ({
      label: `${name} (AUC=${taskMetrics[name].roc_auc?.toFixed(3)})`,
      data: taskMetrics[name].roc_curve.fpr.map((fpr, j) => ({
        x: fpr, y: taskMetrics[name].roc_curve.tpr[j]
      })),
      borderColor: ['#3B82F6', '#10B981', '#F59E0B', '#EF4444'][i % 4],
      fill: false,
      pointRadius: 0,
      borderWidth: 2,
    }))
  };

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center">
        <h2 className="text-xl font-bold text-gray-800">Model Performance Metrics</h2>
        <div className="flex space-x-2">
          {['job_fraud', 'sms_spam', 'phishing'].map(task => (
            <button key={task} onClick={() => setSelectedTask(task)}
              className={`px-4 py-2 rounded-lg text-sm font-medium ${
                selectedTask === task
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
              }`}>
              {task.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
            </button>
          ))}
        </div>
      </div>

      {/* Metrics Table */}
      <div className="bg-white rounded-xl shadow-md overflow-hidden">
        <table className="w-full">
          <thead className="bg-gray-50">
            <tr>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">Model</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">Accuracy</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">Precision</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">Recall</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">F1 Score</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">ROC-AUC</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">PR-AUC</th>
              <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase">Log Loss</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {modelNames.map(name => {
              const m = taskMetrics[name];
              return (
                <tr key={name} className="hover:bg-gray-50">
                  <td className="px-6 py-4 font-medium">{name}</td>
                  <td className="px-6 py-4">{m.accuracy?.toFixed(4)}</td>
                  <td className="px-6 py-4">{m.precision?.toFixed(4)}</td>
                  <td className="px-6 py-4">{m.recall?.toFixed(4)}</td>
                  <td className="px-6 py-4 font-bold text-blue-600">{m.f1?.toFixed(4)}</td>
                  <td className="px-6 py-4">{m.roc_auc?.toFixed(4)}</td>
                  <td className="px-6 py-4">{m.pr_auc?.toFixed(4) || 'N/A'}</td>
                  <td className="px-6 py-4">{m.log_loss?.toFixed(4) || 'N/A'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* ROC Curve */}
      {rocData.datasets.length > 0 && (
        <div className="bg-white rounded-xl shadow-md p-6">
          <h3 className="font-bold mb-4">ROC Curves</h3>
          <div className="h-80">
            <Line data={rocData} options={{
              responsive: true,
              maintainAspectRatio: false,
              scales: {
                x: { title: { display: true, text: 'False Positive Rate' }, min: 0, max: 1 },
                y: { title: { display: true, text: 'True Positive Rate' }, min: 0, max: 1 }
              }
            }} />
          </div>
        </div>
      )}

      {/* Confusion Matrices */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {modelNames.filter(n => taskMetrics[n].confusion_matrix).map(name => (
          <div key={name} className="bg-white rounded-xl shadow-md p-6">
            <h4 className="font-bold mb-3 text-sm">{name} - Confusion Matrix</h4>
            <div className="grid grid-cols-2 gap-1">
              {taskMetrics[name].confusion_matrix.flat().map((val, i) => (
                <div key={i} className={`p-3 text-center rounded font-bold ${
                  i === 0 || i === 3 ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'
                }`}>
                  {val}
                </div>
              ))}
            </div>
            <div className="flex justify-between text-xs text-gray-500 mt-2">
              <span>TN / FP</span>
              <span>FN / TP</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default ModelMetrics;
