import { useState } from 'react';

function UploadForm({ onSubmit }) {
  const [file, setFile] = useState(null);
  const [thresholdFactor, setThresholdFactor] = useState(3.0);
  const [trainSplit, setTrainSplit] = useState(0.75);
  const [targetColumn, setTargetColumn] = useState('');
  const [mode, setMode] = useState('auto');

  function handleSubmit(event) {
    event.preventDefault();
    const formData = new FormData();
    if (file) {
      formData.append('dataFile', file);
    }
    formData.append('thresholdFactor', thresholdFactor);
    formData.append('trainSplit', trainSplit);
    formData.append('targetColumn', targetColumn);
    formData.append('mode', mode);
    onSubmit(formData);
  }

  return (
    <section className="panel">
      <h2>Upload data</h2>
      <form onSubmit={handleSubmit}>
        <label>
          Time series CSV file
          <input type="file" accept=".csv" onChange={(event) => setFile(event.target.files[0])} />
        </label>

        <label>
          Threshold factor
          <input type="number" step="0.1" min="0.5" max="10" value={thresholdFactor} onChange={(e) => setThresholdFactor(e.target.value)} />
        </label>

        <label>
          Train split ratio
          <input type="number" step="0.05" min="0.5" max="0.95" value={trainSplit} onChange={(e) => setTrainSplit(e.target.value)} />
        </label>

        <label>
          Target column (optional)
          <input type="text" placeholder="Leave blank for auto selection" value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)} />
        </label>

        <label>
          Detection mode
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="auto">Auto</option>
            <option value="univariate">Univariate</option>
            <option value="multivariate">Multivariate</option>
          </select>
        </label>

        <button type="submit">Run detection</button>
      </form>
    </section>
  );
}

export default UploadForm;
