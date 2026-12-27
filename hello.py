from google import genai
from google.genai import types

client = genai.Client(http_options=types.HttpOptions(timeout=30000))
response = client.models.generate_content(model="gemini-3.5-flash-lite", contents="Say hi")
print(response.text)
