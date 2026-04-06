import { useState } from 'react';
import UploadForm from './components/UploadForm';
import ResultsPanel from './components/ResultsPanel';

const apiUrl = import.meta.env.VITE_API_URL || 'http://localhost:3001/api/v1';

function App() {
  const [status, setStatus] = useState('idle');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const handleSubmit = async (formData) => {
    setStatus('loading');
    setError('');
    setResult(null);

    try {
      const response = await fetch(`${apiUrl}/detect`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || data.error || 'Detection request failed.');
      }
      setResult(data);
      setStatus('success');
    } catch (err) {
      setError(err.message);
      setStatus('error');
    }
  };

  return (
    <div className="page-shell">
      <header>
        <h1>Time Series Anomaly Detection</h1>
        <p>Upload your CSV or submit numeric timeseries data for univariate or multivariate anomaly detection.</p>
      </header>

      <main>
        <UploadForm onSubmit={handleSubmit} apiUrl={apiUrl} />
        <ResultsPanel status={status} result={result} error={error} />
      </main>

      <footer>
        <span>Backend API: {apiUrl}</span>
      </footer>
    </div>
  );
}

export default App;
