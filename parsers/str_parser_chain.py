from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

print("env loaded successfully",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)

model=ChatHuggingFace(llm=llm)


template1=PromptTemplate(
    template='''
you have to write an brief report on the topic {topic}

''',
input_variables=['topic']

)

template2=PromptTemplate(
    template='''
     you have to write the summary for the text {text} and summary should be of the 5 lines only  
''',
input_variables=['text']
)

parser=StrOutputParser()


chain=template1 | model | parser | template2 | model | parser

res=chain.invoke({'topic':"black hole"})

print(res)

# far better then the normal executin , if we dont use the parser will not be able to use it in the chains , so get simplyfy chian execution.




