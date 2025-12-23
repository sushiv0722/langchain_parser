from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
from dotenv import load_dotenv

import os 


load_dotenv()

print("env file loaded successfully",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)

model=ChatHuggingFace(llm=llm)







