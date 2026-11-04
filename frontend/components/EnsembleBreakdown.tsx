export function EnsembleBreakdown({ data }: { data: Record<string, number> }) {
  const models = Object.entries(data).sort((a, b) => b[1] - a[1]);

  return (
    <div className="space-y-3">
      {models.length === 0 && (
        <div className="text-xs text-ink-500">No ensemble data available.</div>
      )}
      {models.map(([modelName, confidence], i) => (
        <div key={modelName}>
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="text-ink-300 capitalize">{modelName}</span>
            <span className="font-mono text-ink-500">
              {(confidence * 100).toFixed(1)}%
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-base-800">
            <div
              className={`h-full rounded-full ${
                i === 0 ? "bg-green-400" : "bg-base-600"
              }`}
              style={{ width: `${Math.max(2, confidence * 100)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
