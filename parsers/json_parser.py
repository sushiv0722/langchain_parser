from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import os 
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
load_dotenv()

print("env laoded",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)
model=ChatHuggingFace(llm=llm)

parser=JsonOutputParser()

template1=PromptTemplate(
    template='''
      give the name , age , city of an fictional person {format_instruction}
''',
input_variables=[],
partial_variables={'format_instruction':parser.get_format_instructions}
)



chain=template1 | model | parser 
res=chain.invoke({})
print(res)
