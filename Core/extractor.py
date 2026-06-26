# actionable,decision,questions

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
        temperature=0.2,  
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

def build_chain(system_prompt: str):
    llm = get_llm()
    return (
        RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

def extract_action_items(transcript:str)->str:
    chain=build_chain(
        '''You are an expert meeting analyst. From the meeting Transcript,
        extract all action items. For each provide:
        1.task describtion
        2.Owner(who is responsible)
        3.deadline(if mentioned,else write 'not specified')
        format as a numner list,if none found say 'no action items found.'
        '''
    )

    return chain.invoke(transcript)

def extract_decisions(transcript: str) -> str:
    chain = build_chain(
        """
        You are an expert meeting analyst.

        From the meeting transcript, extract all key decisions that were made.
        Format the output as a numbered list.
        If no decisions are found, output exactly:
        'No decision found.'
        """
    )

    return chain.invoke({"transcript": transcript})

def extract_questions(transcript: str) -> str:
    chain = build_chain(
        """
        You are an expert meeting analyst.

        From the meeting transcript, extract all questions that were asked
        during the meeting.

        Format the output as a numbered list.
        If no questions are found, output exactly:
        'No questions found.'
        """
    )

    return chain.invoke({"transcript": transcript})



