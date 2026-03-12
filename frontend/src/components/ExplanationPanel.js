import React from 'react';

function ExplanationPanel({ explanation }) {
  if (!explanation) return null;

  return (
    <div className="bg-white rounded-xl shadow-md p-6">
      <h3 className="text-lg font-bold mb-4">Model Explanation</h3>

      {/* Narrative */}
      <div className="bg-gray-50 rounded-lg p-4 mb-4">
        <p className="text-gray-700">{explanation.narrative}</p>
      </div>

      {/* Risk Level Badge */}
      <div className="flex items-center mb-4">
        <span className="text-sm font-medium mr-2">Risk Level:</span>
        <span className={`px-3 py-1 rounded-full text-sm font-bold ${
          explanation.risk_level === 'High Risk'
            ? 'bg-red-100 text-red-700'
            : explanation.risk_level === 'Suspicious'
            ? 'bg-yellow-100 text-yellow-700'
            : 'bg-green-100 text-green-700'
        }`}>
          {explanation.risk_level}
        </span>
      </div>

      {/* Top Influencing Factors */}
      <div>
        <h4 className="font-medium text-gray-800 mb-2">Top Influencing Factors:</h4>
        <ul className="space-y-2">
          {explanation.top_influencing_factors?.map((factor, i) => (
            <li key={i} className="flex items-start">
              <span className="text-red-500 mr-2 mt-1">&#9679;</span>
              <div>
                <span className="font-medium">{factor.factor}</span>
                {factor.importance !== undefined && (
                  <span className="text-gray-500 text-sm ml-2">
                    (importance: {Math.abs(factor.importance).toFixed(3)})
                  </span>
                )}
              </div>
            </li>
          ))}
        </ul>
      </div>

      {/* Fraud Probability */}
      <div className="mt-4 pt-4 border-t">
        <div className="flex justify-between items-center">
          <span className="text-sm text-gray-600">Fraud Probability</span>
          <span className="font-bold text-lg">
            {(explanation.fraud_probability * 100).toFixed(1)}%
          </span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-3 mt-2">
          <div
            className={`h-3 rounded-full transition-all ${
              explanation.fraud_probability > 0.7
                ? 'bg-red-500'
                : explanation.fraud_probability > 0.3
                ? 'bg-yellow-500'
                : 'bg-green-500'
            }`}
            style={{ width: `${explanation.fraud_probability * 100}%` }}
          />
        </div>
      </div>
    </div>
  );
}

export default ExplanationPanel;
