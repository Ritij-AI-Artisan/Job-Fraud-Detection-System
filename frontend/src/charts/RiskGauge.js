import React from 'react';
import { Chart as ChartJS, ArcElement, Tooltip } from 'chart.js';
import { Doughnut } from 'react-chartjs-2';

ChartJS.register(ArcElement, Tooltip);

function RiskGauge({ score, level }) {
  const getColor = () => {
    if (score >= 70) return { main: '#EF4444', bg: '#FEE2E2' };
    if (score >= 30) return { main: '#F59E0B', bg: '#FEF3C7' };
    return { main: '#10B981', bg: '#D1FAE5' };
  };

  const color = getColor();

  const data = {
    datasets: [{
      data: [score, 100 - score],
      backgroundColor: [color.main, '#E5E7EB'],
      borderWidth: 0,
      circumference: 180,
      rotation: 270,
    }]
  };

  return (
    <div className="relative w-48 mx-auto">
      <Doughnut data={data} options={{
        cutout: '75%',
        plugins: { tooltip: { enabled: false } },
        responsive: true,
      }} />
      <div className="absolute inset-0 flex flex-col items-center justify-end pb-2">
        <span className="text-3xl font-bold" style={{ color: color.main }}>
          {score.toFixed(0)}
        </span>
        <span className={`text-sm font-medium px-2 py-0.5 rounded-full`}
          style={{ backgroundColor: color.bg, color: color.main }}>
          {level}
        </span>
      </div>
    </div>
  );
}

export default RiskGauge;
