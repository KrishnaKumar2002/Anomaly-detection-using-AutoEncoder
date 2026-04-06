function ResultsPanel({ status, result, error }) {
  if (status === 'idle') {
    return <section className="panel"><p>Use the form to upload a dataset and detect anomalies.</p></section>;
  }

  if (status === 'loading') {
    return <section className="panel"><p>Detecting anomalies...</p></section>;
  }

  if (status === 'error') {
    return <section className="panel error"><h2>Error</h2><p>{error}</p></section>;
  }

  return (
    <section className="panel result-panel">
      <h2>Detection Results</h2>
      <p><strong>Mode:</strong> {result.mode}</p>
      <p><strong>Features:</strong> {result.features.join(', ')}</p>
      <p><strong>Threshold:</strong> {result.threshold.toFixed(4)}</p>
      <p><strong>Anomalies detected:</strong> {result.anomalyCount}</p>
      <div className="result-summary">
        <p><strong>Train samples:</strong> {result.trainSamples}</p>
        <p><strong>Test samples:</strong> {result.testSamples}</p>
      </div>

      {result.anomalies.length === 0 ? (
        <p>No anomalies detected for this dataset.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Score</th>
              <th>Actual</th>
              <th>Reconstruction</th>
            </tr>
          </thead>
          <tbody>
            {result.anomalies.map((anomaly, index) => (
              <tr key={index}>
                <td>{anomaly.timestamp}</td>
                <td>{anomaly.score.toFixed(4)}</td>
                <td>{JSON.stringify(anomaly.actual)}</td>
                <td>{JSON.stringify(anomaly.reconstruction)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

export default ResultsPanel;
