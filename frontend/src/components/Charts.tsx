import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, ReferenceLine
} from 'recharts';
import type { PredictionRow } from '../types';

interface GridVsPredictedChartProps {
  predictions: PredictionRow[];
  showActual?: boolean;
}

export function GridVsPredictedChart({ predictions, showActual = false }: GridVsPredictedChartProps) {
  // One column per driver, in predicted order; each series is a dot at that driver's position.
  const data = [...predictions]
    .sort((a, b) => a.pred_pos - b.pred_pos)
    .map((p) => ({
      driver: p.driver,
      team: p.constructor,
      grid: p.grid_pos || null,
      predicted: p.pred_pos,
      actual: p.finish_pos ?? null,
    }));
  const maxPos = Math.max(20, ...data.map((d) => Math.max(d.grid ?? 0, d.predicted, d.actual ?? 0)));

  return (
    <div className="card">
      <h3 className="text-lg font-semibold text-white mb-1">Grid vs Predicted{showActual ? ' vs Actual' : ''}</h3>
      <p className="text-sm text-gray-400 mb-4">
        Drivers in predicted order (red line). Grey dots are starting grid slots{showActual ? ', green dots the actual finish' : ''}.
      </p>
      <ResponsiveContainer width="100%" height={380}>
        <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#38383F" vertical={false} />
          <XAxis
            dataKey="driver"
            stroke="#9CA3AF"
            tick={{ fill: '#9CA3AF', fontSize: 11 }}
            interval={0}
          />
          <YAxis
            reversed
            domain={[1, maxPos]}
            ticks={[1, 5, 10, 15, 20].filter((t) => t <= maxPos)}
            tickFormatter={(v) => `P${v}`}
            stroke="#9CA3AF"
            tick={{ fill: '#9CA3AF', fontSize: 12 }}
            width={40}
          />
          <Tooltip
            contentStyle={{ backgroundColor: '#1F1F27', border: '1px solid #38383F', borderRadius: '8px' }}
            labelStyle={{ color: '#fff', fontWeight: 600 }}
            formatter={(value, name) => [value == null ? '—' : `P${value}`, name]}
            labelFormatter={(label) => {
              const item = data.find((d) => d.driver === label);
              return item ? `${item.driver} · ${item.team}` : String(label);
            }}
          />
          <Line
            dataKey="predicted"
            name="Predicted"
            stroke="#E10600"
            strokeWidth={2}
            dot={{ r: 4, fill: '#E10600' }}
            isAnimationActive={false}
          />
          <Line
            dataKey="grid"
            name="Grid"
            stroke="transparent"
            dot={{ r: 4, fill: '#9CA3AF', stroke: '#9CA3AF' }}
            activeDot={{ r: 6 }}
            isAnimationActive={false}
          />
          {showActual && (
            <Line
              dataKey="actual"
              name="Actual"
              stroke="transparent"
              dot={{ r: 5, fill: '#22C55E', stroke: '#14532D' }}
              activeDot={{ r: 7 }}
              isAnimationActive={false}
            />
          )}
        </LineChart>
      </ResponsiveContainer>
      <div className="flex justify-center gap-6 mt-2 text-sm text-gray-400">
        <span className="flex items-center gap-2"><span className="w-4 h-0.5 bg-f1-red" />Predicted</span>
        <span className="flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-full bg-gray-400" />Grid</span>
        {showActual && (
          <span className="flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-full bg-green-500" />Actual</span>
        )}
      </div>
    </div>
  );
}

interface PositionDeltaChartProps {
  predictions: PredictionRow[];
}

export function PositionDeltaChart({ predictions }: PositionDeltaChartProps) {
  const data = predictions.map((p) => ({
    driver: p.driver,
    fullName: p.driver,
    delta: p.finish_pos !== undefined ? p.pred_pos - p.finish_pos : 0,
    predicted: p.pred_pos,
    actual: p.finish_pos,
  }));

  return (
    <div className="card">
      <h3 className="text-lg font-semibold text-white mb-4">Prediction Accuracy (Delta)</h3>
      <ResponsiveContainer width="100%" height={Math.max(350, data.length * 22)}>
        <BarChart data={data} layout="vertical" margin={{ left: 20, right: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#38383F" horizontal={false} />
          <XAxis 
            type="number" 
            stroke="#9CA3AF"
            tickFormatter={(v) => v > 0 ? `+${v}` : v.toString()}
          />
          <YAxis 
            type="category"
            dataKey="driver" 
            stroke="#9CA3AF"
            width={80}
            tick={{ fill: '#9CA3AF', fontSize: 12 }}
          />
          <Tooltip 
            contentStyle={{ 
              backgroundColor: '#38383F', 
              border: 'none',
              borderRadius: '8px',
              color: '#fff'
            }}
            formatter={(value) => {
              const v = Number(value);
              if (v === 0) return ['Perfect prediction!', 'Delta'];
              if (v > 0) return [`Predicted ${v} positions worse`, 'Delta'];
              return [`Predicted ${Math.abs(v)} positions better`, 'Delta'];
            }}
            labelFormatter={(label) => {
              const item = data.find(d => d.driver === label);
              return item ? `${item.fullName} (P${item.predicted} → P${item.actual})` : String(label);
            }}
          />
          <ReferenceLine x={0} stroke="#6B7280" strokeWidth={2} />
          <Bar dataKey="delta" radius={[0, 4, 4, 0]}>
            {data.map((entry, index) => (
              <Cell 
                key={index} 
                fill={
                  entry.delta === 0 ? '#22C55E' :
                  entry.delta > 0 ? '#EF4444' : '#3B82F6'
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="flex justify-center gap-6 mt-4 text-sm">
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-green-500" />
          <span className="text-gray-400">Perfect</span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-blue-500" />
          <span className="text-gray-400">Under-predicted</span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-red-500" />
          <span className="text-gray-400">Over-predicted</span>
        </div>
      </div>
    </div>
  );
}
