const Redis = require('ioredis');
const config = require('../config');
const logger = require('../middleware/logger');

let cacheClient;
let fallbackCache = new Map();

if (config.redisUrl) {
  cacheClient = new Redis(config.redisUrl);
  cacheClient.on('error', (err) => logger.warn('redis.error', { message: err.message }));
}

async function get(key) {
  if (cacheClient) {
    const value = await cacheClient.get(key);
    if (value) {
      return value;
    }
  }
  return fallbackCache.get(key);
}

async function set(key, value, ttlSeconds = 300) {
  if (cacheClient) {
    await cacheClient.set(key, value, 'EX', ttlSeconds);
    return;
  }
  fallbackCache.set(key, value);
  setTimeout(() => fallbackCache.delete(key), ttlSeconds * 1000);
}

module.exports = { get, set };
