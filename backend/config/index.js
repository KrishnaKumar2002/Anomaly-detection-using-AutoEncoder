require('dotenv').config();

module.exports = {
  port: process.env.PORT ? Number(process.env.PORT) : 3001,
  pythonServiceUrl: process.env.PYTHON_SERVICE_URL || 'http://localhost:8000',
  redisUrl: process.env.REDIS_URL || '',
};
