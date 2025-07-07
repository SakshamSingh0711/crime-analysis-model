import React, { useState } from 'react';
import axios from 'axios';
import './Upload.css';

function Upload() {
  const [excelFile, setExcelFile] = useState(null);
  const [geojsonFile, setGeojsonFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState('');

  const handleSubmit = async (e) => {
  e.preventDefault();
  if (!excelFile || !geojsonFile) {
    setMessage('Both Excel and GeoJSON files are required!');
    return;
  }

  const formData = new FormData();
  formData.append('excelFile', excelFile);
  formData.append('geojsonFile', geojsonFile);

  setLoading(true);
  setMessage('');

  try {
    const response = await axios.post('http://localhost:5050/upload', formData, {
      responseType: 'blob',  // important to receive raw PDF
    });

    // ✅ Open PDF in a new browser tab
    const blob = new Blob([response.data], { type: 'application/pdf' });
    const pdfURL = URL.createObjectURL(blob);
    window.open(pdfURL, '_blank');

    setMessage('✅ PDF generated and opened in new tab!');
  } catch (err) {
    setMessage('❌ Error generating PDF: ' + err.message);
  } finally {
    setLoading(false);
  }
};

  return (
    <div className="upload-container">
      <h1>📊 Crime Report Generator</h1>
      <form onSubmit={handleSubmit} className="upload-form">
        <label>
          Excel File:
          <input type="file" accept=".xlsx" onChange={(e) => setExcelFile(e.target.files[0])} />
        </label>
        <label>
          GeoJSON File:
          <input type="file" accept=".geojson" onChange={(e) => setGeojsonFile(e.target.files[0])} />
        </label>
        <button type="submit" disabled={loading}>
          {loading ? 'Generating...' : 'Generate PDF Report'}
        </button>
      </form>
      <p className="status-message">{message}</p>
    </div>
  );
}

export default Upload;