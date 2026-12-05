import json

path = "evaluation/level2_model_responses.json"

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("DATA TYPE:", type(data).__name__)
print("TOTAL RECORDS:", len(data))

print("\nFIRST RESPONSE:")
print(json.dumps(data[0], indent=4))

print("\nLAST RESPONSE:")
print(json.dumps(data[-1], indent=4))