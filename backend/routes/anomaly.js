const express = require('express');
const multer = require('multer');
const crypto = require('crypto');
const logger = require('../middleware/logger');
const mlClient = require('../services/mlClient');
const cacheService = require('../services/cache');

const router = express.Router();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 20 * 1024 * 1024 } });

function buildRequestHash(body, fileBuffer, query) {
  const hash = crypto.createHash('sha256');
  hash.update(JSON.stringify(body || {}));
  hash.update(JSON.stringify(query || {}));
  if (fileBuffer) {
    hash.update(fileBuffer);
  }
  return hash.digest('hex');
}

router.post('/detect', upload.single('dataFile'), async (req, res, next) => {
  try {
    const payload = req.body || {};
    const file = req.file;
    if (!file && !payload.timeseries) {
      return res.status(400).json({ error: 'Either a CSV file or timeseries JSON body is required.' });
    }

    const cacheKey = buildRequestHash(payload, file?.buffer, req.query);
    const cachedResponse = await cacheService.get(cacheKey);
    if (cachedResponse) {
      logger.info('cache.hit', { cacheKey });
      return res.json(JSON.parse(cachedResponse));
    }

    const result = await mlClient.detect({ file, payload, query: req.query });
    await cacheService.set(cacheKey, JSON.stringify(result), 300);

    res.json(result);
  } catch (error) {
    next(error);
  }
});

module.exports = router;
