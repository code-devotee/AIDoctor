import requests
import time
import json

url = "http://127.0.0.1:8103/"
data = {"question": "吃什么能让皮肤变好？"}

start_time = time.time()

data = json.dumps(data)

res = requests.post(url, data)

cost_time = time.time() - start_time

print("单次查询的耗时:", cost_time, 's')

# res = json.loads(res.text)
# print(res)

print(res.status_code)
print(res.text)