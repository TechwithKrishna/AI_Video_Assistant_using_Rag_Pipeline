import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Access the variables (LangChain automatically looks for GOOGLE_API_KEY, 
# but it's good practice to ensure it's loaded)
secret_key = os.getenv("GOOGLE_API_KEY")

def get_llm():
    # Added missing comma after "google_genai"
    return init_chat_model(
        model="gemini-3.5-flash",
        model_provider="google_genai",
        temperature=0.4,  
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

def split_transcript(transcript:str)->list:
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )
    return splitter.split_text(transcript)

def summarize(transcript:str)->str:
    # 1. Initialize the LLM
    llm = get_llm()

    map_prompt=ChatPromptTemplate.from_messages([
        ("System","Summarize this portion of a meeting transcript concisely"),
        ("human","{text}"),
    ])

    map_chain=map_prompt | llm |StrOutputParser()

    chunks=split_transcript(transcript)

    chunks_summaries=[map_chain.invoke({"text":chunk}) for chunk in chunks]

    combined='\n\n'.join(chunks_summaries)

    combined_prompt=ChatPromptTemplate.from_messages([
        (
            "System",
            "You are a expert meeting summarizer. Combine these partial summarizes",
            "into one final professional meeting summary in bullets points",
        ),
        ("human","{text}"),
    ])

    combined_chain = (
    RunnablePassthrough()
    | RunnableLambda(lambda x: {"text": x})
    | combined_prompt
    | llm
    | StrOutputParser()
    )

    return combined_chain.invoke(combined)

def generate_title(transcript:str)->str:
    llm=get_llm()

    title=ChatPromptTemplate.from_messages([
        (
            "System",
            "Based on the meeting transcript, generate a short professional meeting tittle",
            "(max 8 words). only return the, nothing else.",
        ),
        ("human","{text}"),
    ])

    tittle_chain=(
    RunnablePassthrough()
    | RunnableLambda(lambda x: {"text": x})
    | title
    | llm
    | StrOutputParser()
    )

    return tittle_chain.invoke(transcript[:2000])