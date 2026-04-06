import requests

url = 'http://127.0.0.1:3001/api/v1/detect'
with open('sample_timeseries.csv', 'rb') as f:
    files = {'dataFile': ('sample_timeseries.csv', f, 'text/csv')}
    data = {'thresholdFactor': '3.0', 'trainSplit': '0.75', 'mode': 'auto'}
    resp = requests.post(url, files=files, data=data)
    print('Status:', resp.status_code)
    print(resp.text)
