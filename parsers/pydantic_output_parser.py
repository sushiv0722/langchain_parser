from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
from dotenv import load_dotenv
import os 
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from langchain_core.prompts import PromptTemplate

load_dotenv()

print("env loaded successfully",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)

model=ChatHuggingFace(llm=llm)

class Person(BaseModel):
    name:str=Field(str,description='enter here the name of the person')
    age:int=Field(int,description='enter here the age of the person',gt=18)
    city:str=Field(int,description='enetr the city where person belongs to ')

parser=PydanticOutputParser(pydantic_object=Person)

template1=PromptTemplate(
    template='''
give the name,age ,city of fictional person who belongs to country {country}\n
{format_instruction}
''',
input_variables=['country'],
partial_variables={'format_instruction':parser.get_format_instructions}
)

chain=template1 | model | parser

res=chain.invoke({'country':"india"})

print(parser.parse(res))
