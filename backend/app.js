const express = require('express');
const cors = require('cors');
const helmet = require('helmet');
const morgan = require('morgan');
const anomalyRouter = require('./routes/anomaly');
const logger = require('./middleware/logger');
const config = require('./config');

const app = express();
app.use(helmet());
app.use(cors({ origin: true }));
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true, limit: '10mb' }));
app.use(morgan('combined', { stream: logger.stream }));

app.get('/api/v1/health', (req, res) => {
  res.status(200).json({ status: 'ok', service: 'backend', timestamp: new Date().toISOString() });
});

app.use('/api/v1', anomalyRouter);

app.use((err, req, res, next) => {
  logger.error('UnhandledError', { message: err.message, stack: err.stack });
  res.status(err.status || 500).json({ error: 'Internal server error' });
});

const port = config.port;
app.listen(port, () => {
  logger.info(`Backend API listening on port ${port}`);
});
