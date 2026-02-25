import os
from dotenv import load_dotenv
load_dotenv()
prompt=input("Enter the prompt")
from groq import Groq

context=""
client = Groq(api_key=os.getenv("Groq_api_key"))

response = client.chat.completions.create(
    model="moonshotai/kimi-k2-instruct-0905",
    messages=[{"role": "user", "content": context+"The user will send a medical query so diagnose the patient's problem and ask suitable followups and give solution to it"+prompt}]
)

print(response.choices[0].message.content)
context+=response.choices[0].message.content
