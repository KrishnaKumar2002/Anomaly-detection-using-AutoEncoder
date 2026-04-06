const axios = require('axios');
const FormData = require('form-data');
const logger = require('../middleware/logger');
const config = require('../config');

async function detect({ file, payload, query }) {
  const form = new FormData();
  if (file) {
    form.append('dataFile', file.buffer, file.originalname);
  }
  if (payload.timeseries) {
    form.append('timeseries', JSON.stringify(payload.timeseries));
  }
  form.append('thresholdFactor', payload.thresholdFactor ?? 3.0);
  form.append('trainSplit', payload.trainSplit ?? 0.75);
  form.append('targetColumn', payload.targetColumn || '');
  form.append('mode', payload.mode || 'auto');

  const headers = form.getHeaders();
  const response = await axios.post(`${config.pythonServiceUrl}/detect`, form, { headers, timeout: 120000 });
  logger.info('ml.request', { path: '/detect', status: response.status });
  return response.data;
}

module.exports = { detect };
